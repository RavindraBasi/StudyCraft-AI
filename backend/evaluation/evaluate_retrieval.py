"""
Reproducible Phase 3A Retrieval Evaluation Harness.

Compares:
  A. Dense-only retrieval (Xenova/all-MiniLM-L6-v2 + ChromaDB cosine)
  B. Sparse-only retrieval (SQLite FTS5 BM25)
  C. Hybrid retrieval (Reciprocal Rank Fusion, k=60)

Dataset:
  - 3 academic domains: Computer Networks, Operating Systems, Machine Learning
  - 54 distinct synthetic textbook passages (18 per domain, 1 page per passage)
  - 36 labelled queries: 30 answerable (split into dev/test) + 6 no-answer queries

Controlled benchmarking:
  - Pre-warms ONNX MiniLM embedding model before any timed queries
  - Separates sparse index build duration and embedding time from retrieval latency
  - Runs 3 repeated passes per query with reproducible seeded shuffled strategy order
  - Reports median and P95 latency, Precision@K, Recall@K, Hit Rate@K, MRR, and nDCG@5
  - Evaluates no-answer queries separately (no fabricated abstention mechanism)

Exports results to backend/evaluation/results_phase3a.json.
"""

import json
import math
import os
import random
import shutil
import statistics
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

_EVAL_TMP = tempfile.mkdtemp(prefix="studycraft_eval_p3a_")
os.environ["DATABASE_URL"] = f"sqlite:///{Path(_EVAL_TMP) / 'eval_p3a.db'}"
os.environ["STORAGE_DIR"] = str(Path(_EVAL_TMP) / "storage")
os.environ["CHROMA_DIR"] = str(Path(_EVAL_TMP) / "storage" / "chromadb")

from sqlalchemy import text as sa_text  # noqa: E402
from app.core.database import Base, SessionLocal, engine  # noqa: E402
from app.models.db_models import Document, DocumentChunk  # noqa: E402
from app.services.hybrid_retrieval_service import retrieve_chunks  # noqa: E402
from app.services.sparse_retrieval_service import backfill_sparse_index, ensure_fts_schema  # noqa: E402
from app.services.vector_service import get_embedding_function, index_chunks  # noqa: E402

# 54 distinct synthetic source passages across 3 domains (18 each)
CORPUS: List[Dict[str, Any]] = [
    # --- Computer Networks (doc_net, pages 1..18) ---
    {"doc": "doc_net", "name": "computer_networks.pdf", "page": 1, "chap": "Ch 1: Transport", "sec": "1.1 TCP Handshake", "text": "TCP establishes a connection using the three-way handshake: SYN, SYN-ACK, and ACK segments exchanged between client and server."},
    {"doc": "doc_net", "name": "computer_networks.pdf", "page": 2, "chap": "Ch 1: Transport", "sec": "1.2 Slow Start", "text": "Slow start initializes cwnd to 1 MSS and doubles it each RTT until reaching ssthresh to probe available link capacity safely."},
    {"doc": "doc_net", "name": "computer_networks.pdf", "page": 3, "chap": "Ch 1: Transport", "sec": "1.3 AIMD", "text": "Additive Increase Multiplicative Decrease (AIMD) increments cwnd by 1 MSS per RTT and halves the window when packet loss occurs."},
    {"doc": "doc_net", "name": "computer_networks.pdf", "page": 4, "chap": "Ch 1: Transport", "sec": "1.4 Flow Control", "text": "TCP flow control prevents sender overrun by respecting the receiver advertised window rwnd carried inside acknowledgment headers."},
    {"doc": "doc_net", "name": "computer_networks.pdf", "page": 5, "chap": "Ch 1: Transport", "sec": "1.5 Fast Retransmit", "text": "Fast retransmit triggers immediate packet resending after three duplicate ACKs arrive, avoiding a costly retransmission timeout."},
    {"doc": "doc_net", "name": "computer_networks.pdf", "page": 6, "chap": "Ch 1: Transport", "sec": "1.6 UDP", "text": "UDP is a connectionless transport protocol with an 8-byte header offering best-effort delivery without ordering guarantees."},
    {"doc": "doc_net", "name": "computer_networks.pdf", "page": 7, "chap": "Ch 1: Transport", "sec": "1.7 QUIC", "text": "QUIC runs atop UDP, integrates TLS 1.3 encryption natively, and eliminates head-of-line blocking across multiplexed streams."},
    {"doc": "doc_net", "name": "computer_networks.pdf", "page": 8, "chap": "Ch 2: Network", "sec": "2.1 CIDR", "text": "Classless Inter-Domain Routing (CIDR) allocates variable-length prefixes like /24 or /22 to conserve IPv4 address space."},
    {"doc": "doc_net", "name": "computer_networks.pdf", "page": 9, "chap": "Ch 2: Network", "sec": "2.2 Longest Prefix", "text": "Routers forward IP packets using longest prefix matching (LPM) against their forwarding information base entries."},
    {"doc": "doc_net", "name": "computer_networks.pdf", "page": 10, "chap": "Ch 2: Network", "sec": "2.3 OSPF", "text": "Open Shortest Path First (OSPF) is a link-state interior gateway protocol using Dijkstra shortest path tree computation."},
    {"doc": "doc_net", "name": "computer_networks.pdf", "page": 11, "chap": "Ch 2: Network", "sec": "2.4 BGP", "text": "Border Gateway Protocol (BGP) is a path-vector inter-domain protocol exchanging autonomous system AS_PATH routes over TCP port 179."},
    {"doc": "doc_net", "name": "computer_networks.pdf", "page": 12, "chap": "Ch 2: Network", "sec": "2.5 NAT", "text": "Network Address Translation (NAT) maps private RFC 1918 IPv4 addresses onto public addresses using port translation tables."},
    {"doc": "doc_net", "name": "computer_networks.pdf", "page": 13, "chap": "Ch 2: Network", "sec": "2.6 ARP", "text": "Address Resolution Protocol (ARP) broadcasts requests to discover the link-layer MAC address matching a local IPv4 address."},
    {"doc": "doc_net", "name": "computer_networks.pdf", "page": 14, "chap": "Ch 2: Network", "sec": "2.7 ICMP", "text": "ICMP carries diagnostic error messages such as TTL expired and Destination Unreachable used by ping and traceroute tools."},
    {"doc": "doc_net", "name": "computer_networks.pdf", "page": 15, "chap": "Ch 3: Application", "sec": "3.1 DNS", "text": "Domain Name System (DNS) resolves hostnames to IP addresses hierarchically across root, TLD, and authoritative nameservers."},
    {"doc": "doc_net", "name": "computer_networks.pdf", "page": 16, "chap": "Ch 3: Application", "sec": "3.2 HTTP/2", "text": "HTTP/2 uses binary framing, HPACK header compression, and stream multiplexing over a single persistent TCP connection."},
    {"doc": "doc_net", "name": "computer_networks.pdf", "page": 17, "chap": "Ch 3: Application", "sec": "3.3 TLS", "text": "TLS 1.3 completes encrypted session setup in 1-RTT using Diffie-Hellman key exchange and authenticated symmetric ciphers."},
    {"doc": "doc_net", "name": "computer_networks.pdf", "page": 18, "chap": "Ch 3: Application", "sec": "3.4 Socket Code", "text": "def bind_listen_socket(host, port): sock.setsockopt(SOL_SOCKET, SO_REUSEADDR, 1); sock.bind((host, port)); sock.listen(128)"},

    # --- Operating Systems (doc_os, pages 1..18) ---
    {"doc": "doc_os", "name": "operating_systems.pdf", "page": 1, "chap": "Ch 1: Processes", "sec": "1.1 PCB", "text": "A Process Control Block (PCB) stores process state, program counter, CPU registers, scheduling priority, and open file descriptors."},
    {"doc": "doc_os", "name": "operating_systems.pdf", "page": 2, "chap": "Ch 1: Processes", "sec": "1.2 Context Switch", "text": "Context switching saves the running thread registers into its PCB and restores the next scheduled process state from kernel memory."},
    {"doc": "doc_os", "name": "operating_systems.pdf", "page": 3, "chap": "Ch 1: Processes", "sec": "1.3 Round Robin", "text": "Round Robin CPU scheduling assigns a fixed time quantum q to each ready process in a FIFO queue to guarantee fair response time."},
    {"doc": "doc_os", "name": "operating_systems.pdf", "page": 4, "chap": "Ch 1: Processes", "sec": "1.4 SJF", "text": "Shortest Job First (SJF) yields provably minimal average waiting time among non-preemptive schedulers when burst times are known."},
    {"doc": "doc_os", "name": "operating_systems.pdf", "page": 5, "chap": "Ch 1: Processes", "sec": "1.5 MLFQ", "text": "Multi-Level Feedback Queue (MLFQ) dynamically demotes CPU-bound jobs and boosts aging interactive jobs to prevent starvation."},
    {"doc": "doc_os", "name": "operating_systems.pdf", "page": 6, "chap": "Ch 2: Synchronization", "sec": "2.1 Mutex", "text": "A mutex enforces mutual exclusion so only one thread executes inside a critical section at any instant, preventing race conditions."},
    {"doc": "doc_os", "name": "operating_systems.pdf", "page": 7, "chap": "Ch 2: Synchronization", "sec": "2.2 Semaphore", "text": "Counting semaphores manage pooled resources using atomic wait_sem(s) and signal_sem(s) operations to block or wake threads."},
    {"doc": "doc_os", "name": "operating_systems.pdf", "page": 8, "chap": "Ch 2: Synchronization", "sec": "2.3 Deadlock", "text": "Deadlock requires four Coffman conditions: mutual exclusion, hold and wait, no preemption, and circular wait simultaneously."},
    {"doc": "doc_os", "name": "operating_systems.pdf", "page": 9, "chap": "Ch 2: Synchronization", "sec": "2.4 Banker Algorithm", "text": "Dijkstra Banker Algorithm checks resource allocation safety by verifying a valid completion sequence before granting requests."},
    {"doc": "doc_os", "name": "operating_systems.pdf", "page": 10, "chap": "Ch 3: Memory", "sec": "3.1 Paging", "text": "Paging splits virtual addresses into page numbers and offsets mapped to physical frame numbers through a kernel page table."},
    {"doc": "doc_os", "name": "operating_systems.pdf", "page": 11, "chap": "Ch 3: Memory", "sec": "3.2 TLB", "text": "Translation Lookaside Buffer (TLB) is a small associative hardware cache that accelerates virtual-to-physical address translation."},
    {"doc": "doc_os", "name": "operating_systems.pdf", "page": 12, "chap": "Ch 3: Memory", "sec": "3.3 LRU", "text": "Least Recently Used (LRU) page replacement evicts the frame whose last memory access timestamp is oldest to minimize page faults."},
    {"doc": "doc_os", "name": "operating_systems.pdf", "page": 13, "chap": "Ch 3: Memory", "sec": "3.4 Belady Anomaly", "text": "Belady anomaly occurs under FIFO page replacement when adding extra physical frames paradoxically increases total page faults."},
    {"doc": "doc_os", "name": "operating_systems.pdf", "page": 14, "chap": "Ch 3: Memory", "sec": "3.5 Thrashing", "text": "Thrashing arises when the sum of active process working sets exceeds physical RAM, causing constant page swapping and low CPU usage."},
    {"doc": "doc_os", "name": "operating_systems.pdf", "page": 15, "chap": "Ch 4: Storage", "sec": "4.1 Inodes", "text": "Unix inodes store file metadata, permissions, timestamps, and direct/indirect block pointers separately from directory filenames."},
    {"doc": "doc_os", "name": "operating_systems.pdf", "page": 16, "chap": "Ch 4: Storage", "sec": "4.2 Journaling", "text": "Journaling filesystems write metadata updates to a write-ahead log (WAL) before applying them in place for fast crash recovery."},
    {"doc": "doc_os", "name": "operating_systems.pdf", "page": 17, "chap": "Ch 4: Storage", "sec": "4.3 RAID", "text": "RAID 5 stripes data across N disks with distributed parity blocks, tolerating any single disk failure without data loss."},
    {"doc": "doc_os", "name": "operating_systems.pdf", "page": 18, "chap": "Ch 4: Storage", "sec": "4.4 Fork Call", "text": "def spawn_child_process(): pid = os.fork(); return pid == 0  # copy-on-write shares pages until mutated"},

    # --- Machine Learning (doc_ml, pages 1..18) ---
    {"doc": "doc_ml", "name": "machine_learning.pdf", "page": 1, "chap": "Ch 1: Linear Models", "sec": "1.1 Linear Regression", "text": "Linear regression fits y_hat = w^T x + b by minimizing mean squared error MSE across training observations."},
    {"doc": "doc_ml", "name": "machine_learning.pdf", "page": 2, "chap": "Ch 1: Linear Models", "sec": "1.2 Ridge", "text": "Ridge regression adds an L2 penalty lambda ||w||_2^2 to shrink correlated coefficients and reduce model variance."},
    {"doc": "doc_ml", "name": "machine_learning.pdf", "page": 3, "chap": "Ch 1: Linear Models", "sec": "1.3 Lasso", "text": "Lasso regression adds an L1 penalty lambda ||w||_1 that drives weak feature weights exactly to zero for sparse feature selection."},
    {"doc": "doc_ml", "name": "machine_learning.pdf", "page": 4, "chap": "Ch 1: Linear Models", "sec": "1.4 Logistic", "text": "Logistic regression maps linear logits through the sigmoid function sigma(z) = 1 / (1 + exp(-z)) trained with binary cross-entropy."},
    {"doc": "doc_ml", "name": "machine_learning.pdf", "page": 5, "chap": "Ch 2: Optimization", "sec": "2.1 Gradient Descent", "text": "Stochastic gradient descent updates parameters using noisy mini-batch gradients: theta = theta - eta * grad_loss(theta)."},
    {"doc": "doc_ml", "name": "machine_learning.pdf", "page": 6, "chap": "Ch 2: Optimization", "sec": "2.2 Adam", "text": "Adam optimizer tracks exponential moving averages of first and second gradient moments (m_t and v_t) with bias correction."},
    {"doc": "doc_ml", "name": "machine_learning.pdf", "page": 7, "chap": "Ch 2: Optimization", "sec": "2.3 Backprop", "text": "Backpropagation applies the multivariable chain rule backward through neural network layers to compute exact parameter gradients."},
    {"doc": "doc_ml", "name": "machine_learning.pdf", "page": 8, "chap": "Ch 3: Trees", "sec": "3.1 Entropy", "text": "Decision trees split nodes by maximizing information gain measured via Shannon entropy H(S) = -sum p_i log2(p_i) or Gini impurity."},
    {"doc": "doc_ml", "name": "machine_learning.pdf", "page": 9, "chap": "Ch 3: Trees", "sec": "3.2 Random Forest", "text": "Random Forest averages predictions across bootstrap-aggregated decision trees trained with random feature subsets to lower variance."},
    {"doc": "doc_ml", "name": "machine_learning.pdf", "page": 10, "chap": "Ch 3: Trees", "sec": "3.3 XGBoost", "text": "Gradient boosting fits sequential weak learners to negative residual gradients using regularized additive tree ensembles."},
    {"doc": "doc_ml", "name": "machine_learning.pdf", "page": 11, "chap": "Ch 4: Deep Learning", "sec": "4.1 CNN", "text": "Convolutional Neural Networks (CNNs) apply shared spatial kernels to detect translation-invariant edges, textures, and object parts."},
    {"doc": "doc_ml", "name": "machine_learning.pdf", "page": 12, "chap": "Ch 4: Deep Learning", "sec": "4.2 BatchNorm", "text": "Batch Normalization normalizes layer activations to zero mean and unit variance per mini-batch using learnable gamma and beta parameters."},
    {"doc": "doc_ml", "name": "machine_learning.pdf", "page": 13, "chap": "Ch 4: Deep Learning", "sec": "4.3 Dropout", "text": "Dropout randomly zeroes hidden activations with probability p during training to reduce co-adaptation and limit overfitting."},
    {"doc": "doc_ml", "name": "machine_learning.pdf", "page": 14, "chap": "Ch 4: Deep Learning", "sec": "4.4 Self-Attention", "text": "Scaled dot-product self-attention computes softmax((Q K^T) / sqrt(d_k)) V to model long-range token dependencies in parallel."},
    {"doc": "doc_ml", "name": "machine_learning.pdf", "page": 15, "chap": "Ch 5: Evaluation", "sec": "5.1 ROC AUC", "text": "ROC-AUC evaluates binary classifier ranking quality across every probability threshold comparing true positive and false positive rates."},
    {"doc": "doc_ml", "name": "machine_learning.pdf", "page": 16, "chap": "Ch 5: Evaluation", "sec": "5.2 Bias Variance", "text": "The bias-variance tradeoff decomposes expected error into squared bias (underfitting), variance (overfitting), and irreducible noise."},
    {"doc": "doc_ml", "name": "machine_learning.pdf", "page": 17, "chap": "Ch 5: Evaluation", "sec": "5.3 PCA", "text": "Principal Component Analysis (PCA) projects centered data onto orthogonal eigenvectors of the covariance matrix maximizing variance."},
    {"doc": "doc_ml", "name": "machine_learning.pdf", "page": 18, "chap": "Ch 5: Evaluation", "sec": "5.4 Loss Code", "text": "def compute_f1_score(tp, fp, fn): return (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0"},
]

# 36 labelled queries (30 answerable across 9 categories + 6 no-answer)
QUERIES: List[Dict[str, Any]] = [
    # Exact keyword & acronym queries
    {"id": "q01", "split": "dev", "cat": "exact_keyword", "query": "RFC 1918 IPv4 port translation", "rel": ["doc_net_p12"]},
    {"id": "q02", "split": "test", "cat": "exact_keyword", "query": "AS_PATH TCP port 179", "rel": ["doc_net_p11"]},
    {"id": "q03", "split": "dev", "cat": "exact_keyword", "query": "HPACK header compression binary framing", "rel": ["doc_net_p16"]},
    {"id": "q04", "split": "test", "cat": "acronym", "query": "What does LPM do in routers?", "rel": ["doc_net_p9"]},
    {"id": "q05", "split": "dev", "cat": "acronym", "query": "TLB hardware cache address translation", "rel": ["doc_os_p11"]},
    {"id": "q06", "split": "test", "cat": "acronym", "query": "PCB open file descriptors scheduling priority", "rel": ["doc_os_p1"]},
    {"id": "q07", "split": "test", "cat": "acronym", "query": "MLFQ starvation interactive jobs", "rel": ["doc_os_p5"]},
    {"id": "q08", "split": "dev", "cat": "acronym", "query": "WAL write-ahead log crash recovery", "rel": ["doc_os_p16"]},
    # Programming identifiers
    {"id": "q09", "split": "dev", "cat": "identifier", "query": "SO_REUSEADDR bind_listen_socket", "rel": ["doc_net_p18"]},
    {"id": "q10", "split": "test", "cat": "identifier", "query": "wait_sem signal_sem pooled resources", "rel": ["doc_os_p7"]},
    {"id": "q11", "split": "test", "cat": "identifier", "query": "spawn_child_process copy-on-write", "rel": ["doc_os_p18"]},
    {"id": "q12", "split": "dev", "cat": "identifier", "query": "compute_f1_score tp fp fn", "rel": ["doc_ml_p18"]},
    # Semantic paraphrases (low lexical overlap)
    {"id": "q13", "split": "dev", "cat": "semantic_paraphrase", "query": "How do computers discover the physical Ethernet address of a neighbor on a LAN?", "rel": ["doc_net_p13"]},
    {"id": "q14", "split": "test", "cat": "semantic_paraphrase", "query": "Why does a system spend all its time swapping pages to disk with little useful work?", "rel": ["doc_os_p14"]},
    {"id": "q15", "split": "test", "cat": "semantic_paraphrase", "query": "Which regularization method automatically selects features by forcing weights to zero?", "rel": ["doc_ml_p3"]},
    {"id": "q16", "split": "dev", "cat": "semantic_paraphrase", "query": "Preventing neurons from relying too much on each other by turning some off randomly", "rel": ["doc_ml_p13"]},
    # Definition questions
    {"id": "q17", "split": "test", "cat": "definition", "query": "Explain the four conditions needed for processes to freeze waiting on each other", "rel": ["doc_os_p8"]},
    {"id": "q18", "split": "dev", "cat": "definition", "query": "What is Unix inode metadata storage?", "rel": ["doc_os_p15"]},
    {"id": "q19", "split": "test", "cat": "definition", "query": "Define principal component covariance eigenvectors", "rel": ["doc_ml_p17"]},
    # Comparison questions
    {"id": "q20", "split": "dev", "cat": "comparison", "query": "Difference between Ridge L2 and Lasso L1 penalty", "rel": ["doc_ml_p2", "doc_ml_p3"]},
    {"id": "q21", "split": "test", "cat": "comparison", "query": "Compare TCP flow control rwnd with congestion control cwnd", "rel": ["doc_net_p2", "doc_net_p4"]},
    # Algorithm questions
    {"id": "q22", "split": "dev", "cat": "algorithm", "query": "Dijkstra shortest path link state routing", "rel": ["doc_net_p10"]},
    {"id": "q23", "split": "test", "cat": "algorithm", "query": "Banker safe allocation completion sequence", "rel": ["doc_os_p9"]},
    {"id": "q24", "split": "test", "cat": "algorithm", "query": "Scaled dot product softmax attention Q K V", "rel": ["doc_ml_p14"]},
    {"id": "q25", "split": "dev", "cat": "algorithm", "query": "Chain rule gradients backward neural layers", "rel": ["doc_ml_p7"]},
    # Multi-concept queries
    {"id": "q26", "split": "dev", "cat": "multi_concept", "query": "UDP encrypted multiplexed transport eliminating head of line blocking", "rel": ["doc_net_p6", "doc_net_p7"]},
    {"id": "q27", "split": "test", "cat": "multi_concept", "query": "Three duplicate ACKs fast retransmit vs AIMD halving", "rel": ["doc_net_p3", "doc_net_p5"]},
    {"id": "q28", "split": "test", "cat": "multi_concept", "query": "FIFO page replacement extra frames paradox vs LRU eviction", "rel": ["doc_os_p12", "doc_os_p13"]},
    # Ambiguous / numeric technical terms
    {"id": "q29", "split": "dev", "cat": "ambiguous", "query": "1-RTT encrypted key exchange setup", "rel": ["doc_net_p17"]},
    {"id": "q30", "split": "test", "cat": "ambiguous", "query": "RAID 5 distributed parity single disk failure", "rel": ["doc_os_p17"]},
    # No-answer queries (evaluated separately)
    {"id": "n01", "split": "test", "cat": "no_answer", "query": "Ancient Egyptian pyramid limestone quarrying", "rel": []},
    {"id": "n02", "split": "test", "cat": "no_answer", "query": "Photosynthesis Calvin cycle chlorophyll thylakoid", "rel": []},
    {"id": "n03", "split": "test", "cat": "no_answer", "query": "CRISPR Cas9 eukaryotic genome editing", "rel": []},
    {"id": "n04", "split": "test", "cat": "no_answer", "query": "Renaissance oil painting chiaroscuro technique", "rel": []},
    {"id": "n05", "split": "test", "cat": "no_answer", "query": "Monetary policy central bank quantitative easing", "rel": []},
    {"id": "n06", "split": "test", "cat": "no_answer", "query": "Sourdough fermentation wild yeast gluten", "rel": []},
]


def _seed_corpus() -> Dict[str, Any]:
    Base.metadata.create_all(bind=engine)
    ensure_fts_schema(engine)
    db = SessionLocal()
    chunks_for_chroma: List[Dict[str, Any]] = []
    try:
        for doc_id, fname, title in [
            ("doc_net", "computer_networks.pdf", "Computer Networks"),
            ("doc_os", "operating_systems.pdf", "Operating Systems"),
            ("doc_ml", "machine_learning.pdf", "Machine Learning"),
        ]:
            db.add(Document(
                id=doc_id, filename=fname, display_title=title,
                file_size=1024, page_count=18, status="ready",
                indexing_status="indexed", chunk_count=18,
            ))

        for item in CORPUS:
            cid = f"{item['doc']}_p{item['page']}"
            txt = item["text"]
            db.add(DocumentChunk(
                id=cid,
                document_id=item["doc"],
                document_name=item["name"],
                page_number=item["page"],
                page_start=item["page"],
                page_end=item["page"],
                source_pages_json=json.dumps([item["page"]]),
                chunk_index=item["page"] - 1,
                char_count=len(txt),
                word_count=len(txt.split()),
                text_content=txt,
                chapter_title=item["chap"],
                section_title=item["sec"],
                chunking_strategy="benchmark",
                chunking_version="p3a-eval",
            ))
            chunks_for_chroma.append({
                "chunk_id": cid,
                "document_id": item["doc"],
                "document_name": item["name"],
                "document_title": item["chap"],
                "page_number": item["page"],
                "page_start": item["page"],
                "page_end": item["page"],
                "source_pages": [item["page"]],
                "chunk_index": item["page"] - 1,
                "text": txt,
                "char_count": len(txt),
                "word_count": len(txt.split()),
                "chapter_title": item["chap"],
                "section_title": item["sec"],
                "chunking_strategy": "benchmark",
                "chunking_version": "p3a-eval",
            })
        db.commit()
    finally:
        db.close()

    t_sparse0 = time.perf_counter()
    backfill_stats = backfill_sparse_index(engine)
    sparse_build_ms = (time.perf_counter() - t_sparse0) * 1000

    # Pre-warm embedding model before indexing & timing
    ef = get_embedding_function()
    _ = ef(["warmup query sentence"])

    t_dense0 = time.perf_counter()
    index_chunks(chunks_for_chroma, validate_tokens=True)
    dense_build_ms = (time.perf_counter() - t_dense0) * 1000

    db_size_bytes = Path(engine.url.database).stat().st_size if Path(engine.url.database).exists() else 0
    return {
        "sparse_build_ms": round(sparse_build_ms, 2),
        "dense_build_ms": round(dense_build_ms, 2),
        "sqlite_db_bytes_with_fts5": db_size_bytes,
        "sparse_backfill": backfill_stats,
    }


def _dcg_at_k(relevances: List[int], k: int) -> float:
    return sum((rel / math.log2(idx + 2)) for idx, rel in enumerate(relevances[:k]))


def _compute_metrics_for_query(retrieved_ids: List[str], relevant_ids: Set[str]) -> Dict[str, float]:
    rels = [1 if cid in relevant_ids else 0 for cid in retrieved_ids]
    n_rel = len(relevant_ids)
    p1 = sum(rels[:1]) / 1.0
    p3 = sum(rels[:3]) / 3.0
    p5 = sum(rels[:5]) / 5.0
    r1 = sum(rels[:1]) / n_rel
    r3 = sum(rels[:3]) / n_rel
    r5 = sum(rels[:5]) / n_rel
    hr1 = 1.0 if sum(rels[:1]) > 0 else 0.0
    hr3 = 1.0 if sum(rels[:3]) > 0 else 0.0
    hr5 = 1.0 if sum(rels[:5]) > 0 else 0.0
    rr = 0.0
    for idx, flag in enumerate(rels, start=1):
        if flag == 1:
            rr = 1.0 / idx
            break
    ideal_rels = sorted([1] * min(n_rel, 5) + [0] * max(0, 5 - min(n_rel, 5)), reverse=True)
    idcg5 = _dcg_at_k(ideal_rels, 5)
    ndcg5 = (_dcg_at_k(rels, 5) / idcg5) if idcg5 > 0 else 0.0
    return {
        "p1": p1, "p3": p3, "p5": p5,
        "r1": r1, "r3": r3, "r5": r5,
        "hr1": hr1, "hr3": hr3, "hr5": hr5,
        "mrr": rr, "ndcg5": ndcg5,
    }


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(math.ceil((pct / 100.0) * len(s))) - 1))
    return round(s[idx], 2)


def _aggregate(rows: List[Dict[str, float]]) -> Dict[str, float]:
    keys = ["p1", "p3", "p5", "r1", "r3", "r5", "hr1", "hr3", "hr5", "mrr", "ndcg5"]
    if not rows:
        return {k: 0.0 for k in keys}
    return {k: round(sum(r[k] for r in rows) / len(rows), 4) for k in keys}


def main():
    try:
        build_info = _seed_corpus()
        answerable = [q for q in QUERIES if q["rel"]]
        no_answer = [q for q in QUERIES if not q["rel"]]

        rng = random.Random(42)
        strategies = ["dense", "sparse", "hybrid"]
        latencies: Dict[str, List[float]] = {s: [] for s in strategies}
        per_strategy_rows: Dict[str, List[Dict[str, float]]] = {s: [] for s in strategies}
        by_cat: Dict[str, Dict[str, List[Dict[str, float]]]] = {s: defaultdict(list) for s in strategies}
        by_split: Dict[str, Dict[str, List[Dict[str, float]]]] = {s: defaultdict(list) for s in strategies}
        no_answer_stats: Dict[str, Dict[str, Any]] = {}

        # Warm-up pass (excluded from latency stats)
        db = SessionLocal()
        try:
            for s in strategies:
                retrieve_chunks("TCP congestion control warmup", top_k=5, strategy=s, db=db)

            # Controlled 3 repeated passes with seeded shuffled strategy order
            REPEATS = 3
            for rep in range(REPEATS):
                for q in answerable:
                    order = list(strategies)
                    rng.shuffle(order)
                    for s in order:
                        t0 = time.perf_counter()
                        res = retrieve_chunks(
                            query=q["query"],
                            top_k=5,
                            strategy=s,
                            dense_k=20,
                            sparse_k=20,
                            rrf_k=60,
                            db=db,
                        )
                        ms = (time.perf_counter() - t0) * 1000
                        latencies[s].append(ms)
                        if rep == 0:
                            ids = [r["chunk_id"] for r in res["results"]]
                            m = _compute_metrics_for_query(ids, set(q["rel"]))
                            per_strategy_rows[s].append(m)
                            by_cat[s][q["cat"]].append(m)
                            by_split[s][q["split"]].append(m)

            # Separate no-answer evaluation (recall undefined; inspect returned counts & top scores)
            for s in strategies:
                counts = []
                top_dense = []
                top_sparse = []
                for q in no_answer:
                    res = retrieve_chunks(query=q["query"], top_k=5, strategy=s, db=db)
                    counts.append(res["total_results"])
                    if res["results"]:
                        r0 = res["results"][0]
                        if r0.get("dense_similarity") is not None:
                            top_dense.append(r0["dense_similarity"])
                        if r0.get("sparse_score") is not None:
                            top_sparse.append(r0["sparse_score"])
                no_answer_stats[s] = {
                    "queries": len(no_answer),
                    "avg_results_returned": round(sum(counts) / len(counts), 2),
                    "zero_result_queries": sum(1 for c in counts if c == 0),
                    "avg_top_dense_similarity": round(sum(top_dense) / len(top_dense), 4) if top_dense else None,
                    "avg_top_sparse_score": round(sum(top_sparse) / len(top_sparse), 4) if top_sparse else None,
                }
        finally:
            db.close()

        summary: Dict[str, Any] = {
            "dataset": {
                "domains": ["Computer Networks", "Operating Systems", "Machine Learning"],
                "passages": len(CORPUS),
                "answerable_queries": len(answerable),
                "no_answer_queries": len(no_answer),
                "dev_queries": sum(1 for q in answerable if q["split"] == "dev"),
                "test_queries": sum(1 for q in answerable if q["split"] == "test"),
                "repeats_per_query_for_latency": 3,
                "random_seed": 42,
                "note": "Synthetic 54-passage benchmark; not a production-scale corpus.",
            },
            "config": {"dense_candidate_k": 20, "sparse_candidate_k": 20, "rrf_k": 60, "top_k": 5},
            "index_build": build_info,
            "strategies": {},
            "no_answer": no_answer_stats,
        }

        for s in strategies:
            summary["strategies"][s] = {
                "aggregate": _aggregate(per_strategy_rows[s]),
                "dev": _aggregate(by_split[s]["dev"]),
                "test": _aggregate(by_split[s]["test"]),
                "by_category": {cat: _aggregate(vals) for cat, vals in sorted(by_cat[s].items())},
                "latency_ms": {
                    "samples": len(latencies[s]),
                    "median": round(statistics.median(latencies[s]), 2),
                    "p95": _percentile(latencies[s], 95),
                    "mean": round(statistics.mean(latencies[s]), 2),
                },
            }

        out_path = Path(__file__).resolve().parent / "results_phase3a.json"
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        compact = {
            s: {
                "aggregate": summary["strategies"][s]["aggregate"],
                "latency_ms": summary["strategies"][s]["latency_ms"],
                "test_mrr": summary["strategies"][s]["test"]["mrr"],
                "test_r1": summary["strategies"][s]["test"]["r1"],
            }
            for s in strategies
        }
        print(json.dumps({"index_build": build_info, "strategies": compact, "no_answer": no_answer_stats}, indent=2))
    finally:
        engine.dispose()
        shutil.rmtree(_EVAL_TMP, ignore_errors=True)


if __name__ == "__main__":
    main()
