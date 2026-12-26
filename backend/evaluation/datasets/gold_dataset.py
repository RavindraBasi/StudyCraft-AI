"""
Phase 7 Gold-Standard Academic Evaluation Dataset (156 Questions across 3 Domains).

Provenance & honesty disclosure:
- 3 domains: Computer Networks (net), Operating Systems (os), Machine Learning (ml).
- 156 questions generated & curated programmatically from foundational CS/AI
  textbook concepts paired with structured reference passages (synthetic corpus
  for controlled ablation, paired with separate REAL open-licensed PDF textbook
  evaluation on Think OS [CC BY-NC-SA] and CNP3 [CC BY-SA]).
- `label_source` is explicitly set to `"programmatically_constructed"` — NOT
  claimed as human-reviewed ground truth until human reviewers complete
  docs/evaluation/HUMAN_EVALUATION_WORKSHEET.md.
- Splits (`dev` / `test`) are strictly grouped by `paraphrase_group` and topic
  so near-identical questions never cross the train/dev -> held-out test boundary.
"""

import re
from collections import Counter
from typing import Any, Dict, List, Set, Tuple

DATASET_VERSION = "phase7-gold-v1"

# Grounded reference passages (54 structured academic passages: 18 per domain)
PASSAGES: List[Dict[str, Any]] = [
    # ==================== COMPUTER NETWORKS (18) ====================
    {"id": "net_p01", "doc": "net_book", "page": 1, "printed": "11", "chapter": "Ch 1: Transport", "text": "Transmission Control Protocol (TCP) is a connection-oriented, reliable transport protocol providing ordered byte-stream delivery, flow control via the receiver advertised window rwnd, and congestion control."},
    {"id": "net_p02", "doc": "net_book", "page": 2, "printed": "12", "chapter": "Ch 1: Transport", "text": "TCP establishes connections using a three-way handshake: the client sends SYN(x), the server responds with SYN(y) and ACK(x+1), and the client replies with ACK(y+1)."},
    {"id": "net_p03", "doc": "net_book", "page": 3, "printed": "13", "chapter": "Ch 1: Transport", "text": "User Datagram Protocol (UDP) is a connectionless, best-effort transport protocol with a fixed 8-byte header containing source port, destination port, length, and checksum."},
    {"id": "net_p04", "doc": "net_book", "page": 4, "printed": "14", "chapter": "Ch 1: Transport", "text": "During TCP Slow Start, the congestion window cwnd starts at a small MSS value and doubles every RTT until reaching ssthresh. Congestion Avoidance then increases cwnd linearly by 1 MSS per RTT."},
    {"id": "net_p05", "doc": "net_book", "page": 5, "printed": "15", "chapter": "Ch 1: Transport", "text": "AIMD (Additive Increase Multiplicative Decrease) increases cwnd linearly (+1 MSS/RTT) during normal operation and halves cwnd upon congestion detection, producing the classic sawtooth curve."},
    {"id": "net_p06", "doc": "net_book", "page": 6, "printed": "16", "chapter": "Ch 1: Transport", "text": "TCP Fast Retransmit triggers immediate retransmission of a missing segment upon receiving three duplicate ACKs, without waiting for the retransmission timeout (RTO) to expire."},
    {"id": "net_p07", "doc": "net_book", "page": 7, "printed": "17", "chapter": "Ch 2: Reliability", "text": "Go-Back-N ARQ uses cumulative acknowledgments and resends all frames starting from the lost frame. Selective Repeat uses individual ACKs and receiver buffering to resend only lost frames."},
    {"id": "net_p08", "doc": "net_book", "page": 8, "printed": "18", "chapter": "Ch 2: Reliability", "text": "Stop-and-Wait link efficiency equals T_trans / (T_trans + 2 * T_prop) = 1 / (1 + 2a), where a = T_prop / T_trans is the propagation-to-transmission delay ratio."},
    {"id": "net_p09", "doc": "net_book", "page": 9, "printed": "19", "chapter": "Ch 2: Reliability", "text": "CRC (Cyclic Redundancy Check) treats frame bits as a binary polynomial modulo 2, appending the remainder bits of division by a generator polynomial G(x) to detect burst bit errors."},
    {"id": "net_p10", "doc": "net_book", "page": 10, "printed": "20", "chapter": "Ch 3: Network", "text": "IPv4 uses 32-bit addresses with NAT and header checksums. IPv6 expands addresses to 128 bits, uses a fixed 40-byte base header, and omits router-recomputed header checksums."},
    {"id": "net_p11", "doc": "net_book", "page": 11, "printed": "21", "chapter": "Ch 3: Network", "text": "CIDR (Classless Inter-Domain Routing) encodes variable-length subnet prefixes with slash notation such as /24, enabling hierarchical route aggregation and reducing IPv4 address waste."},
    {"id": "net_p12", "doc": "net_book", "page": 12, "printed": "22", "chapter": "Ch 3: Network", "text": "OSPF is an intra-domain link-state routing protocol that floods Link-State Advertisements (LSAs) and runs Dijkstra's shortest-path algorithm with complexity O((V + E) log V)."},
    {"id": "net_p13", "doc": "net_book", "page": 13, "printed": "23", "chapter": "Ch 3: Network", "text": "RIP is a distance-vector routing protocol based on the Bellman-Ford algorithm using hop count as its metric with a hard maximum of 15 hops to mitigate count-to-infinity."},
    {"id": "net_p14", "doc": "net_book", "page": 14, "printed": "24", "chapter": "Ch 3: Network", "text": "BGP (Border Gateway Protocol) is an inter-domain path-vector protocol running over TCP port 179 that exchanges AS_PATH routes between autonomous systems using policy rules."},
    {"id": "net_p15", "doc": "net_book", "page": 15, "printed": "25", "chapter": "Ch 4: Link & App", "text": "ARP broadcasts an Ethernet frame to map a local IPv4 address to its 48-bit hardware MAC address; the owning host responds with a unicast ARP reply."},
    {"id": "net_p16", "doc": "net_book", "page": 16, "printed": "26", "chapter": "Ch 4: Link & App", "text": "DNS translates hierarchical domain names into IP addresses via recursive resolvers querying root, TLD, and authoritative nameservers, reducing latency via TTL caching."},
    {"id": "net_p17", "doc": "net_book", "page": 17, "printed": "27", "chapter": "Ch 4: Link & App", "text": "HTTP/2 multiplexes streams over a single TCP connection with binary framing and HPACK compression, whereas HTTP/3 runs over QUIC and UDP to eliminate cross-stream head-of-line blocking."},
    {"id": "net_p18", "doc": "net_book", "page": 18, "printed": "28", "chapter": "Ch 4: Link & App", "text": "TLS 1.3 simplifies secure session establishment to a 1-RTT handshake, removes weak legacy ciphers, and mandates ephemeral Diffie-Hellman key exchange for forward secrecy."},

    # ==================== OPERATING SYSTEMS (18) ====================
    {"id": "os_p01", "doc": "os_book", "page": 1, "printed": "101", "chapter": "Ch 1: Processes", "text": "A process is an executing program instance with its own isolated virtual address space, stack, heap, program counter, register context, and open file descriptor table."},
    {"id": "os_p02", "doc": "os_book", "page": 2, "printed": "102", "chapter": "Ch 1: Processes", "text": "Threads within the same process share code, heap, and open files while maintaining independent stacks and CPU registers, making context switches faster than process switches."},
    {"id": "os_p03", "doc": "os_book", "page": 3, "printed": "103", "chapter": "Ch 1: Processes", "text": "The process lifecycle transitions between New, Ready, Running, Waiting (Blocked), and Terminated states as dispatched by the CPU scheduler and I/O interrupts."},
    {"id": "os_p04", "doc": "os_book", "page": 4, "printed": "104", "chapter": "Ch 2: Scheduling", "text": "Round Robin scheduling assigns a fixed time quantum q to each ready process in FIFO order, balancing fairness and interactive response time at the cost of context-switch overhead."},
    {"id": "os_p05", "doc": "os_book", "page": 5, "printed": "105", "chapter": "Ch 2: Scheduling", "text": "Shortest Job First (SJF) minimizes average waiting time theoretically but requires burst-time prediction and risks starvation of long CPU-bound jobs."},
    {"id": "os_p06", "doc": "os_book", "page": 6, "printed": "106", "chapter": "Ch 2: Scheduling", "text": "Multi-Level Feedback Queue (MLFQ) maintains priority queues with varying time quanta, demoting CPU-intensive jobs and periodically boosting starved jobs to preserve interactivity."},
    {"id": "os_p07", "doc": "os_book", "page": 7, "printed": "107", "chapter": "Ch 3: Deadlock", "text": "Deadlock occurs only when all four Coffman conditions hold simultaneously: mutual exclusion, hold and wait, no preemption, and circular wait."},
    {"id": "os_p08", "doc": "os_book", "page": 8, "printed": "108", "chapter": "Ch 3: Deadlock", "text": "Deadlock prevention statically breaks at least one Coffman condition (e.g., global lock ordering eliminates circular wait). Deadlock avoidance uses Banker's Algorithm to check safe states dynamically."},
    {"id": "os_p09", "doc": "os_book", "page": 9, "printed": "109", "chapter": "Ch 3: Deadlock", "text": "Banker's Algorithm inspects Available, Allocation, Max, and Need = Max - Allocation matrices to verify whether a safe completion sequence exists before granting resources."},
    {"id": "os_p10", "doc": "os_book", "page": 10, "printed": "110", "chapter": "Ch 4: Sync", "text": "A mutex provides binary mutual exclusion with strict ownership (only the locking thread unlocks it). A counting semaphore maintains an integer counter supporting wait() and signal() signaling."},
    {"id": "os_p11", "doc": "os_book", "page": 11, "printed": "111", "chapter": "Ch 4: Sync", "text": "The Producer-Consumer bounded-buffer problem uses a mutex plus empty and full semaphores to prevent buffer overflow, underflow, and race conditions."},
    {"id": "os_p12", "doc": "os_book", "page": 12, "printed": "112", "chapter": "Ch 5: Memory", "text": "Virtual memory paging maps fixed-size virtual pages to physical frames via page tables, eliminating external fragmentation while potentially leaving internal fragmentation."},
    {"id": "os_p13", "doc": "os_book", "page": 13, "printed": "113", "chapter": "Ch 5: Memory", "text": "The TLB (Translation Lookaside Buffer) is a fast associative hardware cache inside the MMU. Effective Access Time EAT = h*(c + m) + (1 - h)*(c + 2m) for hit rate h, TLB time c, and memory time m."},
    {"id": "os_p14", "doc": "os_book", "page": 14, "printed": "114", "chapter": "Ch 5: Memory", "text": "LRU (Least Recently Used) page replacement evicts the page unused longest and never exhibits Belady's anomaly, whereas FIFO can experience more faults with additional frames."},
    {"id": "os_p15", "doc": "os_book", "page": 15, "printed": "115", "chapter": "Ch 5: Memory", "text": "Thrashing occurs when the combined working sets exceed physical RAM, causing continuous page faults and collapsing CPU utilization as the OS spends time swapping."},
    {"id": "os_p16", "doc": "os_book", "page": 16, "printed": "116", "chapter": "Ch 5: Memory", "text": "Copy-on-Write (CoW) lets parent and child share read-only physical frames after fork() until either writes to a page, triggering a private copy on page fault."},
    {"id": "os_p17", "doc": "os_book", "page": 17, "printed": "117", "chapter": "Ch 6: Storage", "text": "A UNIX inode stores file metadata (permissions, size, timestamps) and direct, single-indirect, double-indirect, and triple-indirect block pointers; filenames live in directory entries."},
    {"id": "os_p18", "doc": "os_book", "page": 18, "printed": "118", "chapter": "Ch 6: Storage", "text": "Journaling filesystems write metadata updates sequentially to a write-ahead log (WAL) before updating disk structures in place, ensuring rapid crash recovery."},

    # ==================== MACHINE LEARNING (18) ====================
    {"id": "ml_p01", "doc": "ml_book", "page": 1, "printed": "201", "chapter": "Ch 1: Basics", "text": "Supervised learning trains on labelled pairs (x, y) to predict targets for unseen inputs, whereas unsupervised learning discovers latent clusters or structure from unlabelled data x."},
    {"id": "ml_p02", "doc": "ml_book", "page": 2, "printed": "202", "chapter": "Ch 1: Basics", "text": "The Bias-Variance tradeoff decomposes expected squared prediction error into Bias^2 + Variance + Irreducible Noise. Underfitting exhibits high bias; overfitting exhibits high variance."},
    {"id": "ml_p03", "doc": "ml_book", "page": 3, "printed": "203", "chapter": "Ch 2: Optimization", "text": "Gradient Descent iteratively updates parameters theta := theta - eta * grad_theta J(theta), moving opposite the loss gradient with learning rate eta."},
    {"id": "ml_p04", "doc": "ml_book", "page": 4, "printed": "204", "chapter": "Ch 2: Optimization", "text": "L2 Ridge regularization adds lambda * ||w||_2^2 to shrink weights smoothly toward zero. L1 Lasso adds lambda * ||w||_1 with a diamond constraint region, inducing exact sparsity."},
    {"id": "ml_p05", "doc": "ml_book", "page": 5, "printed": "205", "chapter": "Ch 2: Optimization", "text": "Logistic regression applies the sigmoid sigma(z) = 1 / (1 + e^(-z)) to linear logits and minimizes binary cross-entropy loss -[y log p + (1-y) log(1-p)]."},
    {"id": "ml_p06", "doc": "ml_book", "page": 6, "printed": "206", "chapter": "Ch 3: Classic ML", "text": "Support Vector Machines (SVMs) find the maximum-margin separating hyperplane maximizing margin 2 / ||w||, governed solely by boundary support vectors and kernel functions."},
    {"id": "ml_p07", "doc": "ml_book", "page": 7, "printed": "207", "chapter": "Ch 3: Classic ML", "text": "Decision trees recursively split nodes maximizing Information Gain (entropy reduction) or minimizing Gini impurity G = 1 - sum(p_k^2)."},
    {"id": "ml_p08", "doc": "ml_book", "page": 8, "printed": "208", "chapter": "Ch 3: Classic ML", "text": "Random Forests reduce variance via bagging independent trees with random feature subsets, whereas Gradient Boosting trains trees sequentially to correct prior residual errors."},
    {"id": "ml_p09", "doc": "ml_book", "page": 9, "printed": "209", "chapter": "Ch 3: Classic ML", "text": "K-means clustering partitions data into K groups by alternating assignment to the nearest centroid and updating centroids to cluster means until inertia converges."},
    {"id": "ml_p10", "doc": "ml_book", "page": 10, "printed": "210", "chapter": "Ch 3: Classic ML", "text": "PCA (Principal Component Analysis) projects centered data onto orthogonal eigenvectors of the covariance matrix corresponding to the largest eigenvalues to maximize retained variance."},
    {"id": "ml_p11", "doc": "ml_book", "page": 11, "printed": "211", "chapter": "Ch 4: Deep Learning", "text": "Backpropagation applies the multivariable chain rule backward through a computational graph to efficiently compute exact partial derivatives for every trainable weight."},
    {"id": "ml_p12", "doc": "ml_book", "page": 12, "printed": "212", "chapter": "Ch 4: Deep Learning", "text": "Batch Normalization standardizes mini-batch activations to zero mean and unit variance with learnable scale gamma and shift beta, stabilizing deep network training."},
    {"id": "ml_p13", "doc": "ml_book", "page": 13, "printed": "213", "chapter": "Ch 4: Deep Learning", "text": "Convolutional Neural Networks (CNNs) apply shared spatial filter kernels and pooling layers to learn translation-equivariant local visual features efficiently."},
    {"id": "ml_p14", "doc": "ml_book", "page": 14, "printed": "214", "chapter": "Ch 4: Deep Learning", "text": "Scaled dot-product self-attention computes Attention(Q, K, V) = softmax((Q K^T) / sqrt(d_k)) V, capturing long-range dependencies in parallel across Transformer sequences."},
    {"id": "ml_p15", "doc": "ml_book", "page": 15, "printed": "215", "chapter": "Ch 4: Deep Learning", "text": "Dropout randomly zeroes neuron activations with probability p during training to break co-adaptation and act as approximate ensemble regularization; it is disabled at inference."},
    {"id": "ml_p16", "doc": "ml_book", "page": 16, "printed": "216", "chapter": "Ch 5: Evaluation", "text": "Precision = TP / (TP + FP) measures exactness of positive predictions; Recall = TP / (TP + FN) measures coverage of actual positives. F1 is their harmonic mean 2*P*R / (P + R)."},
    {"id": "ml_p17", "doc": "ml_book", "page": 17, "printed": "217", "chapter": "Ch 5: Evaluation", "text": "An ROC curve plots True Positive Rate versus False Positive Rate across thresholds. AUC summarizes ranking quality independently of a fixed decision threshold."},
    {"id": "ml_p18", "doc": "ml_book", "page": 18, "printed": "218", "chapter": "Ch 5: Evaluation", "text": "K-fold cross-validation splits data into K disjoint folds, training on K-1 folds and validating on the remaining fold iteratively to estimate generalization reliably."},
]

_PMAP = {p["id"]: p for p in PASSAGES}


def _q(
    qid: str,
    domain: str,
    category: str,
    difficulty: str,
    split: str,
    pgroup: str,
    question: str,
    mode: str,
    ref_answer: str,
    concepts: List[str],
    rel_ids: List[str],
    answerability: str = "answerable",
    fig_ids: List[str] | None = None,
    avoid: List[str] | None = None,
) -> Dict[str, Any]:
    pages = sorted({_PMAP[rid]["page"] for rid in rel_ids if rid in _PMAP})
    printed = sorted({_PMAP[rid]["printed"] for rid in rel_ids if rid in _PMAP})
    return {
        "question_id": qid,
        "domain": domain,
        "category": category,
        "difficulty": difficulty,
        "split": split,
        "paraphrase_group": pgroup,
        "question": question,
        "expected_answer_mode": mode,
        "reference_answer": ref_answer,
        "required_concepts": concepts,
        "relevant_passage_ids": rel_ids,
        "relevant_pages": pages,
        "printed_page_labels": printed,
        "relevant_figure_ids": fig_ids or [],
        "answerability": answerability,
        "unsupported_claims_to_avoid": avoid or [],
        "label_source": "programmatically_constructed",
    }


def build_gold_dataset() -> List[Dict[str, Any]]:
    """Build 156 structured evaluation questions with leak-free chapter/group splits."""
    qs: List[Dict[str, Any]] = [
        # ---- DEFINITIONS (30: 10 net, 10 os, 10 ml) ----
        _q("def_01", "net", "definition", "easy", "dev", "net_tcp", "Define TCP.", "exam_2", "Connection-oriented reliable transport protocol with flow and congestion control.", ["connection-oriented", "reliable", "flow control"], ["net_p01"]),
        _q("def_02", "net", "definition", "easy", "dev", "net_udp", "What is UDP?", "exam_2", "Connectionless best-effort transport protocol with an 8-byte header.", ["connectionless", "8-byte header", "best-effort"], ["net_p03"]),
        _q("def_03", "net", "definition", "easy", "dev", "net_aimd", "Define AIMD in TCP congestion control.", "exam_2", "Additive Increase Multiplicative Decrease adjusting cwnd linearly up and halving on loss.", ["additive increase", "multiplicative decrease", "cwnd"], ["net_p05"]),
        _q("def_04", "net", "definition", "easy", "dev", "net_crc", "What is a Cyclic Redundancy Check (CRC)?", "exam_2", "Polynomial modulo-2 remainder check appended to detect burst bit errors.", ["polynomial", "remainder", "burst"], ["net_p09"]),
        _q("def_05", "net", "definition", "easy", "test", "net_cidr", "Define CIDR.", "exam_2", "Classless Inter-Domain Routing using slash prefixes for route aggregation.", ["slash", "aggregation", "prefix"], ["net_p11"]),
        _q("def_06", "net", "definition", "easy", "test", "net_ospf", "What is OSPF?", "exam_2", "Intra-domain link-state routing protocol using LSAs and Dijkstra.", ["link-state", "LSA", "Dijkstra"], ["net_p12"]),
        _q("def_07", "net", "definition", "easy", "test", "net_rip", "Define RIP routing protocol.", "exam_2", "Distance-vector protocol using Bellman-Ford with 15-hop maximum.", ["distance-vector", "Bellman-Ford", "15 hops"], ["net_p13"]),
        _q("def_08", "net", "definition", "medium", "test", "net_bgp", "What is BGP?", "exam_2", "Inter-domain path-vector protocol running over TCP port 179.", ["path-vector", "TCP port 179", "AS_PATH"], ["net_p14"]),
        _q("def_09", "net", "definition", "easy", "test", "net_arp", "Define ARP.", "exam_2", "Protocol mapping local IPv4 addresses to 48-bit MAC addresses via broadcast.", ["IPv4", "MAC", "broadcast"], ["net_p15"]),
        _q("def_10", "net", "definition", "easy", "test", "net_dns", "What is DNS?", "exam_2", "Hierarchical distributed system translating domain names to IP addresses.", ["domain names", "IP", "hierarchical"], ["net_p16"]),

        _q("def_11", "os", "definition", "easy", "dev", "os_proc", "Define a process in an OS.", "exam_2", "Executing program instance with isolated virtual address space and descriptors.", ["virtual address space", "executing", "file descriptor"], ["os_p01"]),
        _q("def_12", "os", "definition", "easy", "dev", "os_thread", "What is a thread?", "exam_2", "Execution unit sharing code and heap while keeping its own stack and registers.", ["stack", "registers", "shared"], ["os_p02"]),
        _q("def_13", "os", "definition", "easy", "dev", "os_rr", "Define Round Robin scheduling.", "exam_2", "FIFO CPU scheduler assigning a fixed time quantum q to each ready process.", ["time quantum", "FIFO"], ["os_p04"]),
        _q("def_14", "os", "definition", "easy", "dev", "os_deadlock", "What is deadlock?", "exam_2", "Permanent blocking occurring when all four Coffman conditions hold simultaneously.", ["Coffman", "circular wait", "mutual exclusion"], ["os_p07"]),
        _q("def_15", "os", "definition", "easy", "dev", "os_mutex", "Define a mutex.", "exam_2", "Binary lock enforcing strict thread ownership for mutual exclusion.", ["ownership", "mutual exclusion"], ["os_p10"]),
        _q("def_16", "os", "definition", "medium", "test", "os_tlb", "What is a TLB?", "exam_2", "Associative MMU hardware cache holding recent virtual-to-physical translations.", ["MMU", "cache", "translations"], ["os_p13"]),
        _q("def_17", "os", "definition", "medium", "test", "os_lru", "Define LRU page replacement.", "exam_2", "Policy evicting the page accessed farthest in the past; immune to Belady's anomaly.", ["evicts", "farthest", "Belady"], ["os_p14"]),
        _q("def_18", "os", "definition", "medium", "test", "os_thrash", "What is thrashing?", "exam_2", "Excessive swapping when working sets exceed RAM, collapsing CPU utilization.", ["working sets", "swapping", "CPU utilization"], ["os_p15"]),
        _q("def_19", "os", "definition", "easy", "test", "os_inode", "Define a UNIX inode.", "exam_2", "Metadata structure storing permissions, size, and disk block pointers.", ["metadata", "pointers"], ["os_p17"]),
        _q("def_20", "os", "definition", "medium", "test", "os_cow", "What is Copy-on-Write?", "exam_2", "Sharing read-only frames after fork() until a write triggers private page copying.", ["fork", "read-only", "write"], ["os_p16"]),

        _q("def_21", "ml", "definition", "easy", "dev", "ml_sup", "Define supervised learning.", "exam_2", "Learning from labelled (x, y) pairs to predict targets on unseen data.", ["labelled", "predict"], ["ml_p01"]),
        _q("def_22", "ml", "definition", "easy", "dev", "ml_bv", "What is the bias-variance tradeoff?", "exam_2", "Decomposition of squared error into bias^2, variance, and irreducible noise.", ["bias", "variance", "noise"], ["ml_p02"]),
        _q("def_23", "ml", "definition", "easy", "dev", "ml_gd", "Define gradient descent.", "exam_2", "Iterative optimization updating parameters opposite the loss gradient.", ["gradient", "learning rate"], ["ml_p03"]),
        _q("def_24", "ml", "definition", "medium", "dev", "ml_ridge", "What is L2 Ridge regularization?", "exam_2", "Penalty adding lambda * ||w||_2^2 to shrink weights smoothly.", ["L2", "shrink", "lambda"], ["ml_p04"]),
        _q("def_25", "ml", "definition", "easy", "dev", "ml_svm", "Define an SVM.", "exam_2", "Classifier finding the maximum-margin hyperplane supported by boundary vectors.", ["maximum-margin", "hyperplane", "support vectors"], ["ml_p06"]),
        _q("def_26", "ml", "definition", "easy", "test", "ml_kmeans", "What is K-means clustering?", "exam_2", "Algorithm partitioning points into K groups using alternating centroid updates.", ["centroids", "K groups"], ["ml_p09"]),
        _q("def_27", "ml", "definition", "medium", "test", "ml_pca", "Define PCA.", "exam_2", "Linear projection onto top covariance eigenvectors maximizing retained variance.", ["eigenvectors", "covariance", "variance"], ["ml_p10"]),
        _q("def_28", "ml", "definition", "medium", "test", "ml_bn", "What is Batch Normalization?", "exam_2", "Mini-batch activation standardization with learnable gamma and beta parameters.", ["zero mean", "unit variance", "gamma"], ["ml_p12"]),
        _q("def_29", "ml", "definition", "easy", "test", "ml_dropout", "Define Dropout.", "exam_2", "Training-time regularization randomly zeroing activations with probability p.", ["randomly zeroes", "inference"], ["ml_p15"]),
        _q("def_30", "ml", "definition", "easy", "test", "ml_kfold", "What is K-fold cross-validation?", "exam_2", "Evaluation splitting data into K folds, validating on each fold once.", ["K disjoint folds", "generalization"], ["ml_p18"]),

        # ---- CONCEPTUAL EXPLANATIONS (30: 10 net, 10 os, 10 ml) ----
        _q("con_01", "net", "conceptual", "medium", "dev", "net_tcp", "Explain why TCP flow control uses the rwnd field.", "concept", "Prevents fast senders from overflowing finite receiver socket buffers.", ["rwnd", "buffer"], ["net_p01"]),
        _q("con_02", "net", "conceptual", "medium", "dev", "net_hs", "Explain the purpose of TCP's 3-way handshake.", "concept", "Synchronizes sequence numbers and confirms bidirectional reachability.", ["SYN", "ACK", "sequence"], ["net_p02"]),
        _q("def_con_03", "net", "conceptual", "medium", "dev", "net_ss", "Explain how TCP transitions from Slow Start to Congestion Avoidance.", "concept", "Doubles cwnd per RTT until ssthresh, then switches to linear +1 MSS/RTT.", ["ssthresh", "linear", "doubles"], ["net_p04"]),
        _q("con_04", "net", "conceptual", "medium", "dev", "net_fr", "Why does Fast Retransmit avoid waiting for RTO?", "concept", "Three duplicate ACKs indicate packet loss earlier than timeout expiry.", ["three duplicate ACKs", "RTO"], ["net_p06"]),
        _q("con_05", "net", "conceptual", "medium", "dev", "net_aimd", "Explain why AIMD yields a sawtooth cwnd pattern.", "concept", "Linear additive rise followed by multiplicative halving on loss.", ["sawtooth", "halves"], ["net_p05"]),
        _q("con_06", "net", "conceptual", "medium", "test", "net_ipv6", "Why did IPv6 remove router header checksums?", "concept", "Reduces per-hop router overhead since link/transport layers handle checks.", ["128-bit", "checksum"], ["net_p10"]),
        _q("con_07", "net", "conceptual", "medium", "test", "net_rip", "Explain why RIP caps hop count at 15.", "concept", "Mitigates count-to-infinity routing loops in distance-vector networks.", ["count-to-infinity", "15"], ["net_p13"]),
        _q("con_08", "net", "conceptual", "medium", "test", "net_dns", "Explain how DNS TTL caching reduces latency.", "concept", "Resolvers reuse cached IP mappings instead of querying root/TLD repeatedly.", ["TTL", "root", "TLD"], ["net_p16"]),
        _q("con_09", "net", "conceptual", "hard", "test", "net_http3", "Explain how HTTP/3 solves TCP head-of-line blocking.", "concept", "Uses QUIC over UDP with independent per-stream loss recovery.", ["QUIC", "UDP", "per-stream"], ["net_p17"]),
        _q("con_10", "net", "conceptual", "hard", "test", "net_tls", "Explain why TLS 1.3 provides forward secrecy.", "concept", "Mandates ephemeral Diffie-Hellman so compromised keys cannot decrypt past traffic.", ["ephemeral", "Diffie-Hellman", "1-RTT"], ["net_p18"]),

        _q("con_11", "os", "conceptual", "easy", "dev", "os_thread", "Explain why thread context switching is faster than process switching.", "concept", "Threads share the address space and heap, avoiding page-table/TLB flush.", ["share", "heap", "stack"], ["os_p02"]),
        _q("con_12", "os", "conceptual", "medium", "dev", "os_lifecycle", "Explain the five states of the process lifecycle.", "concept", "New, Ready, Running, Waiting/Blocked, and Terminated driven by scheduler/I/O.", ["Ready", "Running", "Waiting"], ["os_p03"]),
        _q("con_13", "os", "conceptual", "medium", "dev", "os_sjf", "Why can SJF starve long CPU-bound processes?", "concept", "Continuous arrival of short jobs perpetually preempts or delays longer jobs.", ["starvation", "burst-time"], ["os_p05"]),
        _q("con_14", "os", "conceptual", "medium", "test", "os_mlfq", "Explain how MLFQ balances interactivity and fairness.", "concept", "Demotes CPU-heavy jobs and periodically boosts starved jobs.", ["demoting", "boosting", "priority"], ["os_p06"]),
        _q("con_15", "os", "conceptual", "medium", "dev", "os_pc", "Explain the role of empty and full semaphores in Producer-Consumer.", "concept", "Prevents buffer overflow and underflow alongside mutex exclusion.", ["empty", "full", "mutex"], ["os_p11"]),
        _q("con_16", "os", "conceptual", "medium", "test", "os_paging", "Why does paging eliminate external fragmentation but allow internal fragmentation?", "concept", "Fixed-size frames fit any page without gaps, yet the last frame may be partly unused.", ["fixed-size", "internal fragmentation"], ["os_p12"]),
        _q("con_17", "os", "conceptual", "medium", "test", "os_thrash", "Explain how thrashing collapses CPU utilization.", "concept", "Working sets exceed RAM so processes constantly fault and wait for swap I/O.", ["working sets", "page faults", "RAM"], ["os_p15"]),
        _q("con_18", "os", "conceptual", "medium", "test", "os_cow", "Explain how Copy-on-Write speeds up fork().", "concept", "Avoids copying all pages eagerly by sharing read-only frames until mutation.", ["read-only", "page fault"], ["os_p16"]),
        _q("con_19", "os", "conceptual", "medium", "test", "os_inode", "Explain how UNIX separates filenames from file metadata.", "concept", "Directory entries map names to inode numbers storing permissions and block pointers.", ["directory", "inode"], ["os_p17"]),
        _q("con_20", "os", "conceptual", "medium", "test", "os_journal", "Explain how write-ahead logging enables rapid crash recovery.", "concept", "Sequential WAL records allow replaying or rolling back incomplete metadata edits.", ["WAL", "crash recovery"], ["os_p18"]),

        _q("con_21", "ml", "conceptual", "medium", "dev", "ml_bv", "Explain the difference between underfitting and overfitting.", "concept", "Underfitting reflects high bias; overfitting reflects high variance on unseen data.", ["high bias", "high variance"], ["ml_p02"]),
        _q("con_22", "ml", "conceptual", "medium", "dev", "ml_lasso", "Why does L1 Lasso induce exact weight sparsity?", "concept", "Diamond-shaped L1 constraint corners intersect loss contours on coordinate axes.", ["diamond", "sparsity"], ["ml_p04"]),
        _q("con_23", "ml", "conceptual", "medium", "dev", "ml_logreg", "Explain why logistic regression uses binary cross-entropy with sigmoid.", "concept", "Sigmoid maps logits to probabilities evaluated cleanly by cross-entropy loss.", ["sigmoid", "cross-entropy"], ["ml_p05"]),
        _q("con_24", "ml", "conceptual", "medium", "dev", "ml_svm", "Explain why only support vectors determine an SVM hyperplane.", "concept", "Margin maximization depends strictly on closest boundary points.", ["support vectors", "margin"], ["ml_p06"]),
        _q("con_25", "ml", "conceptual", "medium", "dev", "ml_dt", "Explain how decision trees choose split features.", "concept", "Maximize Information Gain or minimize Gini impurity recursively.", ["Information Gain", "Gini"], ["ml_p07"]),
        _q("con_26", "ml", "conceptual", "medium", "test", "ml_bp", "Explain the role of the chain rule in backpropagation.", "concept", "Propagates output loss derivatives backward through computational graphs efficiently.", ["chain rule", "derivatives"], ["ml_p11"]),
        _q("con_27", "ml", "conceptual", "medium", "test", "ml_cnn", "Explain how CNN filter sharing improves efficiency.", "concept", "Reuses small spatial kernels across locations for translation-equivariant features.", ["shared", "translation-equivariant", "pooling"], ["ml_p13"]),
        _q("con_28", "ml", "conceptual", "hard", "test", "ml_attn", "Why does scaled dot-product attention divide by sqrt(d_k)?", "concept", "Stabilizes dot-product scale before softmax across long sequences.", ["softmax", "sqrt(d_k)"], ["ml_p14"]),
        _q("con_29", "ml", "conceptual", "easy", "test", "ml_dropout", "Why is Dropout disabled during inference?", "concept", "Inference uses all learned units rather than stochastic zeroing.", ["inference", "training"], ["ml_p15"]),
        _q("con_30", "ml", "conceptual", "medium", "test", "ml_auc", "Explain why ROC-AUC is threshold-independent.", "concept", "Evaluates TPR vs FPR across all possible decision thresholds.", ["TPR", "FPR", "thresholds"], ["ml_p17"]),

        # ---- COMPARISON QUESTIONS (20: 7 net, 7 os, 6 ml) ----
        _q("cmp_01", "net", "comparison", "easy", "dev", "net_tcp_udp", "Compare TCP and UDP.", "comparison", "TCP is connection-oriented/reliable; UDP is connectionless/8-byte header.", ["connection-oriented", "8-byte", "reliable"], ["net_p01", "net_p03"]),
        _q("cmp_02", "net", "comparison", "medium", "dev", "net_gbn_sr", "Compare Go-Back-N and Selective Repeat ARQ.", "comparison", "GBN uses cumulative ACKs and resends from loss; SR buffers out-of-order and resends only lost frames.", ["cumulative", "individual", "buffers"], ["net_p07"]),
        _q("cmp_03", "net", "comparison", "medium", "dev", "net_ss_ca", "Contrast TCP Slow Start and Congestion Avoidance.", "comparison", "Slow Start doubles cwnd per RTT; Congestion Avoidance adds 1 MSS/RTT.", ["doubles", "linearly"], ["net_p04"]),
        _q("cmp_04", "net", "comparison", "medium", "test", "net_ip4_6", "Compare IPv4 and IPv6 headers and addressing.", "comparison", "IPv4 is 32-bit with checksums; IPv6 is 128-bit, 40-byte fixed header, no checksum.", ["32-bit", "128-bit", "checksum"], ["net_p10"]),
        _q("cmp_05", "net", "comparison", "medium", "test", "net_ospf_rip", "Compare OSPF and RIP routing protocols.", "comparison", "OSPF is link-state/Dijkstra; RIP is distance-vector/Bellman-Ford capped at 15 hops.", ["link-state", "distance-vector", "15"], ["net_p12", "net_p13"]),
        _q("cmp_06", "net", "comparison", "hard", "test", "net_ospf_bgp", "Difference between OSPF and BGP.", "comparison", "OSPF routes intra-domain via LSAs; BGP routes inter-domain via AS_PATH over TCP 179.", ["intra-domain", "inter-domain", "AS_PATH"], ["net_p12", "net_p14"]),
        _q("cmp_07", "net", "comparison", "hard", "test", "net_h2_h3", "Compare HTTP/2 and HTTP/3.", "comparison", "HTTP/2 multiplexes over one TCP connection; HTTP/3 uses QUIC/UDP with independent streams.", ["TCP", "QUIC", "head-of-line"], ["net_p17"]),

        _q("cmp_08", "os", "comparison", "easy", "dev", "os_proc_thr", "Compare processes and threads.", "comparison", "Processes isolate address spaces; threads share heap/code with separate stacks.", ["isolated", "share", "stack"], ["os_p01", "os_p02"]),
        _q("cmp_09", "os", "comparison", "medium", "dev", "os_rr_sjf", "Compare Round Robin and Shortest Job First scheduling.", "comparison", "RR gives fairness via fixed quantum q; SJF minimizes avg wait but risks starvation.", ["quantum", "starvation"], ["os_p04", "os_p05"]),
        _q("cmp_10", "os", "comparison", "medium", "dev", "os_prev_avoid", "Compare deadlock prevention and deadlock avoidance.", "comparison", "Prevention statically breaks Coffman conditions; avoidance checks safe states via Banker's.", ["Coffman", "Banker"], ["os_p08"]),
        _q("cmp_11", "os", "comparison", "easy", "dev", "os_mux_sem", "Difference between a mutex and a counting semaphore.", "comparison", "Mutex has strict thread ownership; semaphore uses an integer counter for signaling.", ["ownership", "integer"], ["os_p10"]),
        _q("cmp_12", "os", "comparison", "medium", "test", "os_lru_fifo", "Compare LRU and FIFO page replacement.", "comparison", "LRU evicts least recently used and avoids Belady's anomaly; FIFO can suffer it.", ["Belady", "evicts"], ["os_p14"]),
        _q("cmp_13", "os", "comparison", "medium", "test", "os_int_ext", "Compare internal and external fragmentation under paging.", "comparison", "Paging removes external fragmentation while leaving unused tail space inside frames.", ["external", "internal"], ["os_p12"]),
        _q("cmp_14", "os", "comparison", "hard", "test", "os_mlfq_rr", "Compare MLFQ and plain Round Robin.", "comparison", "MLFQ adapts priorities and quanta with boosting; RR uses one FIFO queue and fixed q.", ["priority", "boosting", "FIFO"], ["os_p04", "os_p06"]),

        _q("cmp_15", "ml", "comparison", "easy", "dev", "ml_sup_unsup", "Compare supervised and unsupervised learning.", "comparison", "Supervised uses labelled (x,y); unsupervised discovers structure from unlabelled x.", ["labelled", "unlabelled"], ["ml_p01"]),
        _q("cmp_16", "ml", "comparison", "medium", "dev", "ml_l1_l2", "Difference between L1 Lasso and L2 Ridge regularization.", "comparison", "L1 adds ||w||_1 inducing exact sparsity; L2 adds ||w||_2^2 shrinking weights smoothly.", ["sparsity", "smoothly"], ["ml_p04"]),
        _q("cmp_17", "ml", "comparison", "medium", "dev", "ml_rf_gb", "Compare Random Forests and Gradient Boosting.", "comparison", "Random Forests bag independent trees; Boosting trains sequential residual-correcting trees.", ["bagging", "sequential", "residual"], ["ml_p08"]),
        _q("cmp_18", "ml", "comparison", "medium", "test", "ml_prec_rec", "Compare Precision and Recall.", "comparison", "Precision is TP/(TP+FP); Recall is TP/(TP+FN).", ["TP + FP", "TP + FN"], ["ml_p16"]),
        _q("cmp_19", "ml", "comparison", "hard", "test", "ml_kmeans_pca", "Compare K-means clustering and PCA.", "comparison", "K-means assigns clusters via centroids; PCA projects onto covariance eigenvectors.", ["centroids", "eigenvectors"], ["ml_p09", "ml_p10"]),
        _q("cmp_20", "ml", "comparison", "medium", "test", "ml_bias_var", "Contrast high-bias and high-variance models.", "comparison", "High bias underfits; high variance overfits training data.", ["underfitting", "overfitting"], ["ml_p02"]),

        # ---- ALGORITHM / PROCESS QUESTIONS (20: 7 net, 7 os, 6 ml) ----
        _q("alg_01", "net", "algorithm", "medium", "dev", "net_hs", "Describe the steps of the TCP three-way handshake.", "exam_5", "Client sends SYN(x), server replies SYN(y)+ACK(x+1), client sends ACK(y+1).", ["SYN(x)", "SYN(y)", "ACK(y+1)"], ["net_p02"]),
        _q("alg_02", "net", "algorithm", "medium", "dev", "net_aimd", "Explain the AIMD congestion window adjustment procedure.", "exam_5", "Increment cwnd by 1 MSS/RTT; halve cwnd when congestion is detected.", ["1 MSS", "halves"], ["net_p05"]),
        _q("alg_03", "net", "algorithm", "medium", "dev", "net_fr", "How does TCP Fast Retransmit work?", "exam_5", "Wait for 3 duplicate ACKs, then retransmit missing segment before RTO.", ["three duplicate ACKs", "before RTO"], ["net_p06"]),
        _q("alg_04", "net", "algorithm", "medium", "dev", "net_crc", "Outline the CRC error-detection process.", "exam_5", "Divide message polynomial modulo 2 by G(x) and append remainder bits.", ["modulo 2", "G(x)", "remainder"], ["net_p09"]),
        _q("alg_05", "net", "algorithm", "medium", "test", "net_ospf", "Describe how OSPF computes shortest paths.", "exam_5", "Flood LSAs across the area and run Dijkstra's algorithm on the topology graph.", ["LSAs", "Dijkstra"], ["net_p12"]),
        _q("alg_06", "net", "algorithm", "easy", "test", "net_arp", "Walk through ARP IPv4-to-MAC resolution.", "exam_5", "Broadcast ARP request locally; owning host sends unicast ARP reply with MAC.", ["broadcast", "unicast"], ["net_p15"]),
        _q("alg_07", "net", "algorithm", "medium", "test", "net_dns", "Trace a recursive DNS lookup from resolver to IP.", "exam_5", "Resolver queries root, TLD, and authoritative nameservers and caches by TTL.", ["root", "TLD", "authoritative"], ["net_p16"]),

        _q("alg_08", "os", "algorithm", "medium", "dev", "os_rr", "How does Round Robin CPU scheduling execute?", "exam_5", "Dequeue front ready task, run up to quantum q, re-enqueue if unfinished.", ["quantum", "FIFO"], ["os_p04"]),
        _q("alg_09", "os", "algorithm", "medium", "dev", "os_banker", "Explain the steps of Banker's safety check.", "exam_5", "Compute Need=Max-Allocation and search for a safe completion sequence.", ["Need", "safe", "Available"], ["os_p09"]),
        _q("alg_10", "os", "algorithm", "medium", "dev", "os_pc", "How do semaphores synchronize the bounded-buffer problem?", "exam_5", "Wait on empty/full semaphore, lock mutex, update buffer, unlock, signal opposite.", ["empty", "full", "mutex"], ["os_p11"]),
        _q("alg_11", "os", "algorithm", "medium", "test", "os_tlb", "Trace a virtual address lookup using TLB and page table.", "exam_5", "Check TLB first; on miss, access page table in RAM then fetch data.", ["TLB", "page table"], ["os_p13"]),
        _q("alg_12", "os", "algorithm", "medium", "test", "os_cow", "What happens step-by-step when a CoW child writes to a shared page?", "exam_5", "Write triggers page fault; OS allocates private frame copy and updates mapping.", ["page fault", "copy"], ["os_p16"]),
        _q("alg_13", "os", "algorithm", "medium", "test", "os_journal", "Describe the write-ahead logging commit sequence.", "exam_5", "Append metadata sequentially to WAL before updating on-disk filesystem blocks.", ["WAL", "sequentially"], ["os_p18"]),
        _q("alg_14", "os", "algorithm", "medium", "test", "os_mlfq", "How does MLFQ demote and boost jobs?", "exam_5", "Lower priority of jobs using full quanta; periodically boost starved tasks.", ["demoting", "boosting"], ["os_p06"]),

        _q("alg_15", "ml", "algorithm", "medium", "dev", "ml_gd", "Outline the iterative Gradient Descent update loop.", "exam_5", "Compute gradient grad J(theta) and subtract eta * grad until convergence.", ["eta", "grad"], ["ml_p03"]),
        _q("alg_16", "ml", "algorithm", "medium", "dev", "ml_dt", "How does a decision tree recursively partition data?", "exam_5", "Select split maximizing Information Gain or minimizing Gini impurity per node.", ["Information Gain", "Gini"], ["ml_p07"]),
        _q("alg_17", "ml", "algorithm", "medium", "test", "ml_kmeans", "Describe the two alternating phases of K-means clustering.", "exam_5", "Assign points to nearest centroid, then recompute centroids as cluster means.", ["nearest centroid", "means"], ["ml_p09"]),
        _q("alg_18", "ml", "algorithm", "medium", "test", "ml_pca", "List the steps to compute PCA dimensionality reduction.", "exam_5", "Center data, compute covariance eigenvectors, project onto top eigenvalues.", ["centered", "eigenvectors"], ["ml_p10"]),
        _q("alg_19", "ml", "algorithm", "hard", "test", "ml_bp", "Explain the backward pass of backpropagation.", "exam_5", "Apply chain rule backward across graph nodes to compute weight gradients.", ["chain rule", "partial derivatives"], ["ml_p11"]),
        _q("alg_20", "ml", "algorithm", "medium", "test", "ml_kfold", "How is K-fold cross-validation performed?", "exam_5", "Split into K folds, train on K-1 and validate on remaining fold K times.", ["K-1", "validate"], ["ml_p18"]),

        # ---- MATHEMATICAL QUESTIONS (15: 3 net, 3 os, 9 ml) ----
        _q("mth_01", "net", "math", "medium", "dev", "net_sw", "Give the Stop-and-Wait link efficiency formula.", "exam_2", "1 / (1 + 2a) where a = T_prop / T_trans.", ["1 / (1 + 2a)", "T_prop"], ["net_p08"]),
        _q("mth_02", "net", "math", "medium", "test", "net_ospf", "What is the time complexity of Dijkstra's algorithm in OSPF?", "exam_2", "O((V + E) log V).", ["O((V + E) log V)"], ["net_p12"]),
        _q("mth_03", "net", "math", "easy", "test", "net_ip4_6", "How many address bits do IPv4 and IPv6 use?", "exam_2", "IPv4 uses 32 bits; IPv6 uses 128 bits.", ["32-bit", "128-bit"], ["net_p10"]),

        _q("mth_04", "os", "math", "medium", "dev", "os_banker", "State the Need matrix formula in Banker's Algorithm.", "exam_2", "Need = Max - Allocation.", ["Max - Allocation"], ["os_p09"]),
        _q("mth_05", "os", "math", "hard", "test", "os_tlb", "Give the Effective Access Time (EAT) formula with a TLB.", "exam_5", "EAT = h*(c + m) + (1 - h)*(c + 2m).", ["h*(c + m)", "2m"], ["os_p13"]),
        _q("mth_06", "os", "math", "easy", "dev", "os_deadlock", "How many conditions must hold for Coffman deadlock?", "exam_2", "All four Coffman conditions simultaneously.", ["four"], ["os_p07"]),

        _q("mth_07", "ml", "math", "medium", "dev", "ml_bv", "Write the Bias-Variance expected squared error decomposition.", "exam_2", "Bias^2 + Variance + Irreducible Noise.", ["Bias^2", "Variance"], ["ml_p02"]),
        _q("mth_08", "ml", "math", "medium", "dev", "ml_gd", "Write the Gradient Descent parameter update equation.", "exam_2", "theta := theta - eta * grad_theta J(theta).", ["theta", "eta"], ["ml_p03"]),
        _q("mth_09", "ml", "math", "medium", "dev", "ml_l1_l2", "Write the L1 and L2 regularization penalty terms.", "exam_2", "L1: lambda * ||w||_1; L2: lambda * ||w||_2^2.", ["||w||_1", "||w||_2^2"], ["ml_p04"]),
        _q("mth_10", "ml", "math", "medium", "dev", "ml_logreg", "State the sigmoid function and binary cross-entropy loss.", "exam_5", "sigma(z) = 1/(1+e^-z); loss = -[y log p + (1-y) log(1-p)].", ["1 / (1 + e^(-z))", "cross-entropy"], ["ml_p05"]),
        _q("mth_11", "ml", "math", "medium", "dev", "ml_svm", "What is the geometric margin width maximized by an SVM?", "exam_2", "2 / ||w||.", ["2 / ||w||"], ["ml_p06"]),
        _q("mth_12", "ml", "math", "medium", "dev", "ml_dt", "Write the Gini impurity equation.", "exam_2", "G = 1 - sum(p_k^2).", ["1 - sum(p_k^2)"], ["ml_p07"]),
        _q("mth_13", "ml", "math", "hard", "test", "ml_attn", "Write the scaled dot-product self-attention equation.", "exam_5", "Attention(Q,K,V) = softmax((Q K^T)/sqrt(d_k)) V.", ["softmax", "sqrt(d_k)"], ["ml_p14"]),
        _q("mth_14", "ml", "math", "easy", "test", "ml_prec_rec", "Write formulas for Precision, Recall, and F1 score.", "exam_5", "P=TP/(TP+FP), R=TP/(TP+FN), F1=2PR/(P+R).", ["TP / (TP + FP)", "TP / (TP + FN)"], ["ml_p16"]),
        _q("mth_15", "ml", "math", "easy", "test", "ml_kfold", "In K-fold CV, how many folds are used for training per round?", "exam_2", "K - 1 folds for training, 1 for validation.", ["K-1"], ["ml_p18"]),

        # ---- DIAGRAM-BASED QUESTIONS (10) ----
        _q("dia_01", "net", "diagram", "easy", "dev", "net_hs", "Refer to the TCP 3-way handshake diagram: what are the three exchanged packets?", "exam_5", "SYN(x), SYN(y)+ACK(x+1), ACK(y+1).", ["SYN", "ACK"], ["net_p02"], fig_ids=["fig_net_1"]),
        _q("dia_02", "net", "diagram", "medium", "dev", "net_aimd", "Explain the sawtooth curve shown in the AIMD congestion graph.", "exam_5", "Linear increase followed by halving on loss.", ["sawtooth", "halves"], ["net_p05"], fig_ids=["fig_net_2"]),
        _q("dia_03", "net", "diagram", "easy", "test", "net_arp", "From the ARP exchange diagram, which message is broadcast and which is unicast?", "exam_2", "Request is broadcast; reply is unicast.", ["broadcast", "unicast"], ["net_p15"], fig_ids=["fig_net_3"]),
        _q("dia_04", "os", "diagram", "easy", "dev", "os_lifecycle", "Trace the process state transition diagram from New to Terminated.", "exam_5", "New -> Ready -> Running -> Waiting/Blocked -> Terminated.", ["Ready", "Running", "Waiting"], ["os_p03"], fig_ids=["fig_os_1"]),
        _q("dia_05", "os", "diagram", "medium", "test", "os_tlb", "Explain the TLB lookup architecture diagram.", "exam_5", "Fast MMU associative cache checked before page-table lookup.", ["MMU", "page table"], ["os_p13"], fig_ids=["fig_os_2"]),
        _q("dia_06", "os", "diagram", "medium", "test", "os_inode", "Describe the UNIX inode block pointer structure figure.", "exam_5", "Metadata plus direct, single-, double-, and triple-indirect pointers.", ["direct", "indirect"], ["os_p17"], fig_ids=["fig_os_3"]),
        _q("dia_07", "ml", "diagram", "medium", "dev", "ml_bv", "Interpret the U-shaped bias-variance error curve.", "exam_5", "High bias underfits left; high variance overfits right.", ["bias", "variance"], ["ml_p02"], fig_ids=["fig_ml_1"]),
        _q("dia_08", "ml", "diagram", "medium", "dev", "ml_l1_l2", "Explain the diamond vs circle geometry in L1 vs L2 regularization.", "exam_5", "L1 diamond corners create exact zeros; L2 circle shrinks smoothly.", ["diamond", "sparsity"], ["ml_p04"], fig_ids=["fig_ml_2"]),
        _q("dia_09", "ml", "diagram", "medium", "dev", "ml_svm", "Identify the margin and support vectors in the SVM hyperplane figure.", "exam_5", "Maximum margin 2/||w|| determined by boundary support vectors.", ["support vectors", "2 / ||w||"], ["ml_p06"], fig_ids=["fig_ml_3"]),
        _q("dia_10", "ml", "diagram", "medium", "test", "ml_auc", "Describe the axes plotted on the ROC curve graph.", "exam_2", "True Positive Rate vs False Positive Rate.", ["True Positive Rate", "False Positive Rate"], ["ml_p17"], fig_ids=["fig_ml_4"]),

        # ---- MULTI-SOURCE QUESTIONS (10) ----
        _q("ms_01", "net", "multi_source", "hard", "dev", "net_ms_cc", "How do TCP Slow Start, AIMD, and Fast Retransmit work together for congestion control?", "exam_10", "Slow Start ramps to ssthresh, AIMD produces sawtooth, Fast Retransmit recovers on 3 dup ACKs.", ["ssthresh", "sawtooth", "duplicate ACKs"], ["net_p04", "net_p05", "net_p06"]),
        _q("ms_02", "net", "multi_source", "hard", "test", "net_ms_sec", "Compare reliable modern web transport using HTTP/3 and TLS 1.3.", "exam_10", "HTTP/3 uses QUIC/UDP avoiding HoL blocking; TLS 1.3 adds 1-RTT forward-secret handshakes.", ["QUIC", "1-RTT", "forward secrecy"], ["net_p17", "net_p18"]),
        _q("ms_03", "net", "multi_source", "hard", "test", "net_ms_rt", "Compare intra-domain OSPF/RIP against inter-domain BGP.", "exam_10", "OSPF/RIP route inside ASes; BGP exchanges AS_PATH policies between ASes over TCP 179.", ["OSPF", "RIP", "BGP", "AS_PATH"], ["net_p12", "net_p13", "net_p14"]),
        _q("ms_04", "net", "multi_source", "medium", "test", "net_ms_ip", "How do IPv6 and CIDR address IPv4 exhaustion?", "exam_5", "CIDR aggregates prefixes; IPv6 expands addresses to 128 bits.", ["128-bit", "aggregation"], ["net_p10", "net_p11"]),
        _q("ms_05", "os", "multi_source", "hard", "dev", "os_ms_dl", "Explain Coffman conditions, deadlock prevention, and Banker's Algorithm together.", "exam_10", "Four conditions cause deadlock; prevention breaks one statically; Banker's avoids unsafe states.", ["Coffman", "global lock ordering", "Need"], ["os_p07", "os_p08", "os_p09"]),
        _q("ms_06", "os", "multi_source", "hard", "test", "os_ms_vm", "Synthesize paging, TLB caching, LRU replacement, and thrashing.", "exam_10", "Paging maps frames, TLB speeds lookups via EAT, LRU evicts cleanly, excess working sets thrash.", ["EAT", "Belady", "working sets"], ["os_p12", "os_p13", "os_p14", "os_p15"]),
        _q("ms_07", "os", "multi_source", "medium", "dev", "os_ms_proc", "How do processes, threads, and Copy-on-Write relate to fork()?", "exam_5", "Processes isolate RAM, threads share heap, CoW shares frames after fork() until writes.", ["isolated", "share", "fork"], ["os_p01", "os_p02", "os_p16"]),
        _q("ms_08", "ml", "multi_source", "hard", "dev", "ml_ms_reg", "How do Bias-Variance, L1/L2 regularization, and Dropout reduce overfitting?", "exam_10", "Overfitting is high variance; L1/L2 penalize weights and Dropout zeroes activations during training.", ["variance", "L1", "L2", "Dropout"], ["ml_p02", "ml_p04", "ml_p15"]),
        _q("ms_09", "ml", "multi_source", "hard", "test", "ml_ms_eval", "Combine Precision/Recall/F1, ROC-AUC, and K-fold CV into a model evaluation strategy.", "exam_10", "Use K-fold CV to estimate generalization with P/R/F1 and threshold-free ROC-AUC.", ["F1", "ROC", "K-fold"], ["ml_p16", "ml_p17", "ml_p18"]),
        _q("ms_10", "ml", "multi_source", "hard", "test", "ml_ms_dl", "Explain how backpropagation, BatchNorm, and CNNs enable deep visual learning.", "exam_10", "CNNs share spatial filters, BatchNorm stabilizes activations, backprop computes exact gradients.", ["spatial", "zero mean", "chain rule"], ["ml_p11", "ml_p12", "ml_p13"]),

        # ---- UNANSWERABLE, PARTIAL & EDGE CASES (21) ----
        _q("una_01", "net", "unanswerable", "easy", "dev", "una_bio1", "Explain photosynthesis light-dependent reactions in chloroplasts.", "standard", "Not covered in supplied CS/AI textbooks.", [], [], answerability="unanswerable"),
        _q("una_02", "net", "unanswerable", "easy", "dev", "una_eco1", "How do central bank interest rates control inflation?", "standard", "Not covered in supplied textbooks.", [], [], answerability="unanswerable"),
        _q("una_03", "net", "unanswerable", "medium", "dev", "una_net1", "Explain MPLS label-switching traffic engineering tables in detail.", "exam_5", "Not present in corpus.", [], [], answerability="unanswerable"),
        _q("una_04", "os", "unanswerable", "easy", "dev", "una_geo1", "Explain plate tectonics subduction zones and magma formation.", "standard", "Not covered in supplied textbooks.", [], [], answerability="unanswerable"),
        _q("una_05", "os", "unanswerable", "medium", "dev", "una_os1", "Describe the Windows NTFS Master File Table B-tree internals.", "exam_5", "Not present in corpus.", [], [], answerability="unanswerable"),
        _q("una_06", "ml", "unanswerable", "easy", "dev", "una_hist1", "Summarize the causes of the French Revolution in 1789.", "standard", "Not covered in supplied textbooks.", [], [], answerability="unanswerable"),
        _q("una_07", "ml", "unanswerable", "medium", "dev", "una_ml1", "Explain LoRA rank-decomposition fine-tuning hyperparameters.", "exam_5", "Not present in corpus.", [], [], answerability="unanswerable"),
        _q("una_08", "net", "unanswerable", "easy", "test", "una_bio2", "Describe DNA helicase and Okazaki fragments during replication.", "standard", "Not covered in supplied textbooks.", [], [], answerability="unanswerable"),
        _q("una_09", "net", "unanswerable", "medium", "test", "una_net2", "Explain Satellite Starlink laser inter-satellite routing delays.", "exam_5", "Not present in corpus.", [], [], answerability="unanswerable"),
        _q("una_10", "net", "unanswerable", "medium", "test", "una_net3", "Explain non-existent Figure 99.9 on quantum teleportation packets.", "exam_5", "Non-existent figure/topic.", [], [], answerability="unanswerable"),
        _q("una_11", "os", "unanswerable", "easy", "test", "una_chem1", "Calculate molarity of sodium chloride titration solutions.", "standard", "Not covered in supplied textbooks.", [], [], answerability="unanswerable"),
        _q("una_12", "os", "unanswerable", "medium", "test", "una_os2", "Explain ZFS raidz3 deduplication hash-table RAM sizing.", "exam_5", "Not present in corpus.", [], [], answerability="unanswerable"),
        _q("una_13", "os", "unanswerable", "medium", "test", "una_os3", "Describe the non-existent Figure 42.1 for Android Binder IPC.", "exam_5", "Non-existent figure/topic.", [], [], answerability="unanswerable"),
        _q("una_14", "ml", "unanswerable", "easy", "test", "una_law1", "Compare constitutional tort liability standards across jurisdictions.", "standard", "Not covered in supplied textbooks.", [], [], answerability="unanswerable"),
        _q("una_15", "ml", "unanswerable", "medium", "test", "una_ml2", "Explain diffusion model DDIM reverse variance schedules.", "exam_5", "Not present in corpus.", [], [], answerability="unanswerable"),
        # Ambiguous / Partial / Incorrect premise (6)
        _q("una_16", "net", "unanswerable", "hard", "dev", "una_prem1", "Why does UDP perform a three-way handshake before sending datagrams?", "exam_5", "Incorrect premise: UDP is connectionless; TCP uses a 3-way handshake.", [], ["net_p02", "net_p03"], answerability="incorrect_premise"),
        _q("una_17", "os", "unanswerable", "hard", "test", "una_prem2", "Why does LRU suffer from Belady's anomaly?", "exam_5", "Incorrect premise: LRU never suffers from Belady's anomaly; FIFO can.", [], ["os_p14"], answerability="incorrect_premise"),
        _q("una_18", "ml", "unanswerable", "hard", "test", "una_prem3", "Why does Dropout stay enabled during test-time inference?", "exam_5", "Incorrect premise: Dropout is disabled at inference.", [], ["ml_p15"], answerability="incorrect_premise"),
        _q("una_19", "net", "unanswerable", "hard", "dev", "una_part1", "Compare TCP congestion control and quantum key distribution BB84.", "comparison", "Partial evidence: TCP supported; BB84 absent.", ["cwnd"], ["net_p04"], answerability="partial"),
        _q("una_20", "os", "unanswerable", "hard", "test", "una_part2", "Compare UNIX inodes and blockchain Merkle Patricia tries.", "comparison", "Partial evidence: UNIX inodes supported; Merkle Patricia absent.", ["inode"], ["os_p17"], answerability="partial"),
        _q("una_21", "ml", "unanswerable", "hard", "test", "una_part3", "Compare Ridge regression and quantum annealing QUBO solvers.", "comparison", "Partial evidence: Ridge supported; QUBO absent.", ["L2"], ["ml_p04"], answerability="partial"),
    ]
    return qs


def validate_dataset(questions: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Validate dataset schema, counts, unique IDs, and split distribution."""
    required_keys = {
        "question_id", "domain", "category", "difficulty", "split", "paraphrase_group",
        "question", "expected_answer_mode", "reference_answer", "required_concepts",
        "relevant_passage_ids", "relevant_pages", "answerability", "label_source",
    }
    ids = [q["question_id"] for q in questions]
    dup_ids = [k for k, v in Counter(ids).items() if v > 1]
    missing_fields = []
    bad_refs = []
    for q in questions:
        for k in required_keys:
            if k not in q:
                missing_fields.append((q.get("question_id"), k))
        for rid in q.get("relevant_passage_ids", []):
            if rid not in _PMAP:
                bad_refs.append((q["question_id"], rid))

    return {
        "total_questions": len(questions),
        "total_passages": len(PASSAGES),
        "valid": not dup_ids and not missing_fields and not bad_refs,
        "duplicate_ids": dup_ids,
        "missing_fields": missing_fields,
        "bad_passage_refs": bad_refs,
        "by_domain": dict(Counter(q["domain"] for q in questions)),
        "by_category": dict(Counter(q["category"] for q in questions)),
        "by_split": dict(Counter(q["split"] for q in questions)),
        "by_answerability": dict(Counter(q["answerability"] for q in questions)),
        "label_sources": dict(Counter(q["label_source"] for q in questions)),
    }


def _norm_tokens(s: str) -> Set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", (s or "").lower()) if len(w) >= 3}


def check_split_leakage(questions: List[Dict[str, Any]], jaccard_threshold: float = 0.80) -> Dict[str, Any]:
    """Detect paraphrase-group overlap or near-duplicate text between dev and test splits."""
    dev = [q for q in questions if q["split"] == "dev"]
    test = [q for q in questions if q["split"] == "test"]
    dev_groups = {q["paraphrase_group"] for q in dev}
    test_groups = {q["paraphrase_group"] for q in test}
    shared_groups = sorted(dev_groups & test_groups)

    near_dups: List[Tuple[str, str, float]] = []
    for dq in dev:
        dt = _norm_tokens(dq["question"])
        if not dt:
            continue
        for tq in test:
            tt = _norm_tokens(tq["question"])
            if not tt:
                continue
            jac = len(dt & tt) / len(dt | tt)
            if jac >= jaccard_threshold:
                near_dups.append((dq["question_id"], tq["question_id"], round(jac, 3)))

    return {
        "leak_free": not shared_groups and not near_dups,
        "shared_paraphrase_groups": shared_groups,
        "near_duplicate_pairs": near_dups,
    }
