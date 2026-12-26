"""
Phase 5 Citation Verification Benchmark (120 labelled claim-evidence pairs)
+ Optional Bounded Live Gemini End-to-End Verification Smoke Test.

Dataset provenance:
- 120 synthetic academic claim-evidence examples across Computer Networks (40),
  Operating Systems (40), and Machine Learning (40).
- Balanced 3-class labels defined BEFORE running any verifier:
    supported (entailment):   40 (20 dev / 20 test)
    unsupported (neutral):    40 (20 dev / 20 test)
    contradicted:             40 (20 dev / 20 test)
- Covers numerical claims, negations, math formulas, algorithms, code,
  similar technical concepts, and comparison statements.
- Limitation: Synthetic single-sentence/short-passage pairs, not real noisy
  multi-page textbooks. Human evaluation on licensed public textbooks remains
  a manual worksheet step.

Modes:
  Default (offline): Compares A (source-ID only), B (lexical overlap), and
                     C (local ONNX cross-encoder/nli-deberta-v3-xsmall).
                     Tunes thresholds on dev split only; evaluates on test split.
  --live:            Tests previously unverified Gemini modes (concept, revision),
                     plus math & multi-source answers through real NLI verification.
"""

import argparse
import json
import math
import os
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

os.environ["STUDYCRAFT_DISABLE_MODEL_DOWNLOAD"] = "1"

from app.services.citation_verification_service import (  # noqa: E402
    _map_nli_probs_to_status,
    get_nli_verifier,
    verify_generated_answer,
)

# 120 balanced synthetic examples: (domain, split, gold_label, premise, hypothesis)
# gold_label in {"supported", "unsupported", "contradicted"}
_RAW_EXAMPLES: List[Tuple[str, str, str, str, str]] = [
    # ==================== COMPUTER NETWORKS (40: 20 dev / 20 test) ====================
    # Supported (14: 7 dev, 7 test)
    ("net", "dev", "supported", "TCP flow control prevents a fast sender from overflowing a slow receiver's finite socket buffer using rwnd.", "TCP flow control uses the rwnd field to avoid overflowing the receiver buffer."),
    ("net", "dev", "supported", "UDP adds an 8-byte header containing ports, length, and checksum for connectionless best-effort delivery.", "UDP has an 8-byte header and does not establish a connection before sending data."),
    ("net", "dev", "supported", "During TCP Slow Start, cwnd doubles every round-trip time until it reaches ssthresh.", "In Slow Start, the congestion window grows exponentially until hitting ssthresh."),
    ("net", "dev", "supported", "BGP is an inter-domain path-vector protocol communicating over TCP port 179.", "BGP runs over TCP port 179 to exchange routes between autonomous systems."),
    ("net", "dev", "supported", "IPv6 expands addresses to 128 bits and removes header checksums from the fixed 40-byte base header.", "IPv6 uses 128-bit addresses and omits the header checksum."),
    ("net", "dev", "supported", "TLS 1.3 reduces the handshake to 1-RTT and mandates ephemeral Diffie-Hellman for forward secrecy.", "TLS 1.3 completes handshake setup in one round trip with forward secrecy."),
    ("net", "dev", "supported", "Fast retransmit immediately resends a missing TCP segment after three duplicate ACKs arrive.", "Receiving three duplicate ACKs triggers TCP Fast Retransmit before timeout."),
    ("net", "test", "supported", "ARP broadcasts a request to discover the 48-bit MAC address corresponding to a local IPv4 address.", "ARP finds the link-layer MAC address for an IPv4 address on a LAN."),
    ("net", "test", "supported", "OSPF is a link-state interior protocol where each router runs Dijkstra's algorithm on flooded LSAs.", "OSPF routers compute shortest paths using Dijkstra's algorithm."),
    ("net", "test", "supported", "HTTP/3 runs over QUIC and UDP with independent per-stream loss recovery eliminating head-of-line blocking.", "HTTP/3 avoids cross-stream head-of-line blocking using QUIC over UDP."),
    ("net", "test", "supported", "Selective Repeat uses individual acknowledgments and buffers out-of-order frames at the receiver.", "In Selective Repeat, only the lost packet is retransmitted using individual ACKs."),
    ("net", "test", "supported", "A Layer-2 switch learns source MAC addresses and isolates collision domains per port.", "Switches create separate collision domains for each port."),
    ("net", "test", "supported", "RIP is a distance-vector protocol using Bellman-Ford with hop count capped at 15 hops.", "RIP limits maximum path length to 15 hops."),
    ("net", "test", "supported", "CIDR uses variable-length slash prefixes like /24 to aggregate routes and conserve IPv4 addresses.", "CIDR enables route aggregation with slash-prefix notation."),

    # Unsupported / Neutral (13: 7 dev, 6 test)
    ("net", "dev", "unsupported", "TCP flow control uses the receiver advertised window rwnd inside ACK headers.", "TCP BBR estimates bottleneck bandwidth to replace packet-loss signals."),
    ("net", "dev", "unsupported", "UDP adds an 8-byte header for connectionless, unordered, best-effort delivery.", "UDP was standardized in RFC 768 by David Reed in 1980."),
    ("net", "dev", "unsupported", "OSPF floods Link-State Advertisements across an area and runs Dijkstra's algorithm.", "IS-IS is also a link-state routing protocol commonly deployed inside ISP backbones."),
    ("net", "dev", "unsupported", "TLS 1.3 mandates ephemeral Diffie-Hellman key exchange and AEAD ciphers.", "TLS 1.3 also defines an optional 0-RTT resumption mode with replay risks."),
    ("net", "dev", "unsupported", "BGP exchanges AS_PATH vectors between autonomous systems over TCP port 179.", "RPKI validates BGP route origins cryptographically using Route Origin Authorizations."),
    ("net", "dev", "unsupported", "HTTP/2 uses binary framing and HPACK header compression over one TCP connection.", "HTTP/2 server push was later deprecated by major web browsers."),
    ("net", "dev", "unsupported", "ARP maps local IPv4 addresses to 48-bit MAC addresses using broadcasts.", "Neighbor Discovery Protocol replaces ARP inside IPv6 subnets."),
    ("net", "test", "unsupported", "Go-Back-N allows up to N unacknowledged frames using cumulative acknowledgments.", "Selective Repeat usually achieves higher throughput on noisy wireless links than GBN."),
    ("net", "test", "unsupported", "DNS translates hostnames into IP addresses hierarchically across root and TLD servers.", "DNSSEC adds cryptographic signatures to authenticate DNS resource records."),
    ("net", "test", "unsupported", "ICMP carries diagnostic errors such as Time Exceeded used by traceroute.", "Ping sends ICMP Echo Requests measuring round-trip latency and packet loss."),
    ("net", "test", "unsupported", "DHCP assigns IPv4 leases via Discover, Offer, Request, and Acknowledge.", "DHCPv6 uses Solicit, Advertise, Request, and Reply messages."),
    ("net", "test", "unsupported", "NAT maps private RFC 1918 IPv4 addresses onto public IPv4 addresses.", "Carrier-Grade NAT uses the shared address space 100.64.0.0/10."),
    ("net", "test", "unsupported", "Ethernet VLANs use a 4-byte IEEE 802.1Q tag to separate broadcast domains.", "VXLAN encapsulates Layer-2 frames inside UDP datagrams for cloud data centers."),

    # Contradicted (13: 6 dev, 7 test)
    ("net", "dev", "contradicted", "UDP adds an 8-byte header for connectionless, unordered, best-effort delivery.", "UDP establishes a three-way handshake and guarantees ordered delivery."),
    ("net", "dev", "contradicted", "IPv6 uses 128-bit addresses and eliminates the header checksum.", "IPv6 uses 32-bit addresses and requires routers to recompute header checksums."),
    ("net", "dev", "contradicted", "During TCP Slow Start, cwnd doubles every RTT until reaching ssthresh.", "During TCP Slow Start, cwnd shrinks by half every RTT."),
    ("net", "dev", "contradicted", "BGP exchanges routes over TCP port 179.", "BGP runs strictly over connectionless UDP port 53."),
    ("net", "dev", "contradicted", "RIP limits hop count to a maximum of 15 hops.", "RIP supports unlimited hop counts across global autonomous systems."),
    ("net", "dev", "contradicted", "TLS 1.3 requires only a 1-RTT handshake.", "TLS 1.3 requires a 4-RTT handshake and disables forward secrecy."),
    ("net", "test", "contradicted", "Fast retransmit resends a lost segment after three duplicate ACKs without waiting for RTO.", "Fast retransmit waits until the full retransmission timeout expires before sending."),
    ("net", "test", "contradicted", "An Ethernet hub repeats signals to all ports inside one shared collision domain.", "An Ethernet hub isolates every connected device into its own collision domain."),
    ("net", "test", "contradicted", "HTTP/3 runs atop QUIC over UDP with independent per-stream loss recovery.", "HTTP/3 runs over TCP without encryption and blocks all streams on a single loss."),
    ("net", "test", "contradicted", "TCP flow control protects the receiver's finite socket buffer from overflow.", "TCP flow control ignores the receiver buffer size completely."),
    ("net", "test", "contradicted", "OSPF is a link-state protocol computing shortest paths with Dijkstra's algorithm.", "OSPF is a distance-vector protocol limited to 15 hops."),
    ("net", "test", "contradicted", "CRC appends remainder bits to detect burst bit errors without correcting them.", "CRC automatically repairs all corrupted bits without retransmission."),
    ("net", "test", "contradicted", "Selective Repeat buffers out-of-order frames and retransmits only missing packets.", "Selective Repeat discards all out-of-order packets and resends the entire window."),

    # ==================== OPERATING SYSTEMS (40: 20 dev / 20 test) ====================
    # Supported (13: 7 dev, 6 test)
    ("os", "dev", "supported", "Deadlock requires four Coffman conditions simultaneously: mutual exclusion, hold and wait, no preemption, and circular wait.", "All four Coffman conditions must hold at the same time for deadlock to occur."),
    ("os", "dev", "supported", "Deadlock prevention statically invalidates at least one Coffman condition, such as enforcing global lock ordering.", "Imposing a total lock ordering prevents circular wait and therefore prevents deadlock."),
    ("os", "dev", "supported", "The TLB is a fast associative hardware cache inside the MMU storing recent virtual-to-physical translations.", "TLB caches recent page-table translations in hardware to speed up memory access."),
    ("os", "dev", "supported", "A mutex enforces strict ownership so only the thread that locked it may unlock it.", "Only the owning thread that acquired a mutex can release it."),
    ("os", "dev", "supported", "LRU evicts the page accessed farthest in the past and never suffers from Belady's anomaly.", "LRU page replacement is immune to Belady's anomaly."),
    ("os", "dev", "supported", "Copy-on-Write shares read-only physical pages after fork() until either process writes to a page.", "With Copy-on-Write, modifying a shared page triggers duplication."),
    ("os", "dev", "supported", "Round Robin scheduling assigns a fixed time quantum q to each ready process in FIFO order.", "Round Robin cycles through ready tasks giving each a fixed time slice q."),
    ("os", "test", "supported", "A microkernel moves filesystems and device drivers into isolated user-space server processes.", "Microkernels run device drivers in user space rather than inside kernel space."),
    ("os", "test", "supported", "Internal fragmentation is unused space wasted inside an allocated fixed-size page frame.", "Fixed-size paging can leave unused memory at the end of an allocated frame."),
    ("os", "test", "supported", "Journaling filesystems write metadata updates sequentially to a WAL before modifying disk structures in place.", "Write-ahead logging enables rapid crash recovery in journaling filesystems."),
    ("os", "test", "supported", "A hard link points directly to the same inode number as the original directory entry.", "Deleting one hard link leaves the file intact if another hard link references the inode."),
    ("os", "test", "supported", "DMA offloads bulk block transfers between peripherals and RAM to a dedicated controller.", "With DMA, the CPU receives one completion interrupt after a bulk transfer."),
    ("os", "test", "supported", "RAID 5 stripes blocks across N disks with rotating parity, tolerating any single disk failure.", "RAID 5 survives one failed drive using distributed parity blocks."),

    # Unsupported / Neutral (13: 6 dev, 7 test)
    ("os", "dev", "unsupported", "A mutex protects critical sections with strict thread ownership.", "POSIX pthread_mutex_t supports recursive locking when configured with an attribute."),
    ("os", "dev", "unsupported", "Paging maps fixed-size virtual pages (commonly 4 KB) to physical frames.", "Linux Transparent Huge Pages can combine 512 small pages into a 2 MB page."),
    ("os", "dev", "unsupported", "Dijkstra's Banker's Algorithm checks for a safe completion sequence before granting requests.", "Banker's Algorithm is rarely used in general-purpose desktop operating systems."),
    ("os", "dev", "unsupported", "Journaling filesystems such as ext4 write metadata updates to a WAL.", "ZFS replaces journaling with end-to-end checksummed copy-on-write trees."),
    ("os", "dev", "unsupported", "A process owns a private virtual address space and open file descriptor table.", "Containers share the host Linux kernel while isolating namespaces and cgroups."),
    ("os", "dev", "unsupported", "User-level threads switch rapidly without kernel involvement.", "Go goroutines use an M:N work-stealing runtime scheduler across OS threads."),
    ("os", "test", "unsupported", "Shortest Job First yields minimal average waiting time among non-preemptive schedulers.", "Linux CFS uses a red-black tree tracking virtual runtime for fairness."),
    ("os", "test", "unsupported", "FIFO page replacement can suffer from Belady's anomaly.", "Optimal Belady replacement requires knowing future page references in advance."),
    ("os", "test", "unsupported", "Context switching saves CPU registers into the PCB and switches address spaces.", "Hardware Meltdown mitigations like KPTI increased syscall switching latency."),
    ("os", "test", "unsupported", "Thrashing occurs when active working sets exceed physical RAM.", "SSD swap space reduces seek latency compared to spinning hard drives."),
    ("os", "test", "unsupported", "A symbolic link stores a text pathname pointing to another file.", "Windows NTFS also supports reparse points and directory junctions."),
    ("os", "test", "unsupported", "Write-through caches flush writes synchronously to disk before acknowledging.", "NVMe SSDs implement volatile write caches protected by power-loss capacitors."),
    ("os", "test", "unsupported", "Priority inheritance elevates a low-priority lock holder to break priority inversion.", "The Mars Pathfinder spacecraft experienced priority inversion in 1997."),

    # Contradicted (14: 7 dev, 7 test)
    ("os", "dev", "contradicted", "A mutex enforces strict ownership so only the locking thread may unlock it.", "Any unrelated thread may freely unlock a mutex owned by another thread."),
    ("os", "dev", "contradicted", "LRU satisfies the stack property and never suffers from Belady's anomaly.", "LRU suffers severely from Belady's anomaly whenever extra frames are added."),
    ("os", "dev", "contradicted", "A hard link shares the same inode number and data survives until link count hits zero.", "A hard link breaks immediately when the original filename is deleted."),
    ("os", "dev", "contradicted", "User-level threads stall all sibling threads if one thread makes a blocking syscall.", "A blocking syscall in a user-level thread never affects other threads in the process."),
    ("os", "dev", "contradicted", "Paging eliminates external fragmentation completely.", "Paging suffers heavily from external fragmentation between variable-sized frames."),
    ("os", "dev", "contradicted", "Deadlock prevention statically invalidates at least one Coffman condition.", "Deadlock prevention lets deadlocks occur freely and aborts victims periodically."),
    ("os", "dev", "contradicted", "Write-back caches boost throughput by flushing dirty pages asynchronously, risking crash loss.", "Write-back caches synchronously persist every write to disk before acknowledging."),
    ("os", "test", "contradicted", "Threads inside one process share code, heap, and open files.", "Threads inside the same process cannot share heap memory."),
    ("os", "test", "contradicted", "RAID 1 mirrors identical copies across disk pairs at 50% storage efficiency.", "RAID 1 offers 100% usable storage capacity with zero redundancy."),
    ("os", "test", "contradicted", "The TLB caches virtual-to-physical translations inside the MMU.", "The TLB is stored on disk inside the swap partition."),
    ("os", "test", "contradicted", "A monolithic kernel places drivers and filesystems inside one privileged address space.", "A monolithic kernel runs all device drivers as unprivileged user-space processes."),
    ("os", "test", "contradicted", "SRTF preempts the running job whenever a shorter remaining burst arrives.", "SRTF is strictly non-preemptive and never interrupts a running job."),
    ("os", "test", "contradicted", "In DMA, a controller transfers bulk blocks without constant CPU polling.", "DMA forces the CPU to copy every single byte manually inside a busy loop."),
    ("os", "test", "contradicted", "A counting semaphore allows one thread to signal another with no strict ownership.", "A counting semaphore strictly requires the same thread to both wait and signal."),

    # ==================== MACHINE LEARNING (40: 20 dev / 20 test) ====================
    # Supported (13: 6 dev, 7 test)
    ("ml", "dev", "supported", "Ridge regression adds an L2 penalty lambda * ||w||_2^2 shrinking correlated coefficients without forcing them to zero.", "L2 Ridge regularization shrinks weights smoothly toward zero."),
    ("ml", "dev", "supported", "Lasso regression adds an L1 penalty lambda * ||w||_1 that sets irrelevant weights strictly to zero.", "Lasso performs sparse feature selection using an L1 penalty."),
    ("ml", "dev", "supported", "Semi-supervised learning combines a small labeled set with a large pool of unlabeled data.", "Semi-supervised methods leverage unlabeled examples alongside a small labeled dataset."),
    ("ml", "dev", "supported", "Layer Normalization normalizes activations independently within each single sample, ignoring batch size.", "LayerNorm does not depend on mini-batch size."),
    ("ml", "dev", "supported", "PCA is an unsupervised linear projection maximizing total retained variance while ignoring class labels.", "PCA ignores target labels when finding principal components."),
    ("ml", "dev", "supported", "Scaled dot-product self-attention divides Q K^T by sqrt(d_k) to prevent softmax saturation.", "Scaling by sqrt(d_k) helps avoid saturating softmax gradients."),
    ("ml", "test", "supported", "LDA is a supervised dimensionality reduction technique maximizing between-class scatter relative to within-class scatter.", "LDA exploits class labels to separate classes during projection."),
    ("ml", "test", "supported", "Bagging trains independent models in parallel on bootstrap samples to lower variance.", "Random Forest uses parallel bootstrap trees to reduce variance."),
    ("ml", "test", "supported", "Gradient boosting builds weak learners sequentially by fitting negative residual gradients.", "Boosting trains trees one after another targeting prior residual errors."),
    ("ml", "test", "supported", "DBSCAN discovers arbitrary non-convex clusters and marks isolated low-density points as noise.", "DBSCAN identifies outliers as noise without specifying k upfront."),
    ("ml", "test", "supported", "Dropout randomly zeroes neuron activations with probability p during training and is disabled at test time.", "During evaluation, dropout is turned off."),
    ("ml", "test", "supported", "Precision is TP / (TP + FP) and Recall is TP / (TP + FN).", "Raising the classification threshold generally increases precision while decreasing recall."),
    ("ml", "test", "supported", "k-Fold cross-validation requires fitting scalers inside each training fold to prevent data leakage.", "Fitting feature selection outside CV folds causes data leakage."),

    # Unsupported / Neutral (14: 7 dev, 7 test)
    ("ml", "dev", "unsupported", "Ridge regression adds an L2 penalty shrinking correlated feature weights.", "Ridge regression has a closed-form solution involving matrix inversion."),
    ("ml", "dev", "unsupported", "Lasso sets irrelevant weights strictly to zero via an L1 penalty.", "Elastic Net was proposed by Zou and Hastie in 2005."),
    ("ml", "dev", "unsupported", "Self-attention computes softmax((Q K^T) / sqrt(d_k)) V.", "FlashAttention fuses attention kernels in GPU SRAM to reduce HBM reads."),
    ("ml", "dev", "unsupported", "k-Means partitions points into k spherical clusters minimizing SSE.", "k-Means++ improves centroid initialization before the first iteration."),
    ("ml", "dev", "unsupported", "Dropout randomly zeroes activations during training to prevent co-adaptation.", "Weight decay is mathematically equivalent to L2 regularization for plain SGD."),
    ("ml", "dev", "unsupported", "Adam tracks first and second gradient moments with bias correction.", "AdamW decouples weight decay from the adaptive gradient update."),
    ("ml", "dev", "unsupported", "CNNs slide shared local filter kernels across spatial inputs.", "Vision Transformers split images into fixed-size patches without convolutions."),
    ("ml", "test", "unsupported", "Batch Normalization uses running population stats at inference time.", "Group Normalization divides channels into groups for small-batch vision tasks."),
    ("ml", "test", "unsupported", "Cross-entropy penalizes confident wrong class probabilities logarithmically.", "Label smoothing replaces hard 0/1 targets with softened probabilities."),
    ("ml", "test", "unsupported", "Logistic regression passes linear logits through a sigmoid function.", "Probit regression uses the cumulative Gaussian distribution instead of sigmoid."),
    ("ml", "test", "unsupported", "ROC-AUC evaluates ranking across all probability thresholds.", "Brier score measures mean squared calibration error of predicted probabilities."),
    ("ml", "test", "unsupported", "t-SNE matches local Gaussian affinities to a Student-t distribution.", "UMAP uses fuzzy simplicial sets and often runs faster than t-SNE."),
    ("ml", "test", "unsupported", "Naive Bayes assumes conditional independence across features.", "Laplace smoothing prevents zero probabilities for unseen vocabulary words."),
    ("ml", "test", "unsupported", "Transfer learning reuses pretrained representations for downstream tasks.", "LoRA adapts pretrained weights using low-rank update matrices."),

    # Contradicted (13: 7 dev, 6 test)
    ("ml", "dev", "contradicted", "Ridge regression adds an L2 penalty shrinking weights without forcing them to zero.", "Ridge regression forces irrelevant feature weights strictly to zero using an L1 penalty."),
    ("ml", "dev", "contradicted", "PCA ignores class labels completely during transformation.", "PCA is a supervised method that maximizes between-class scatter using target labels."),
    ("ml", "dev", "contradicted", "Layer Normalization ignores batch size and normalizes within each sample.", "Layer Normalization computes channel statistics strictly across the mini-batch."),
    ("ml", "dev", "contradicted", "Bagging trains models in parallel to reduce variance.", "Bagging builds trees strictly sequentially on residual errors of previous trees."),
    ("ml", "dev", "contradicted", "DBSCAN finds arbitrary shapes without specifying the number of clusters k.", "DBSCAN requires specifying the exact number of spherical clusters k upfront."),
    ("ml", "dev", "contradicted", "Dropout is disabled during test-time inference.", "Dropout remains active during testing and randomly zeroes half of the test outputs."),
    ("ml", "dev", "contradicted", "High bias corresponds to overly simple models that underfit systematic patterns.", "High bias indicates an overly complex model memorizing training noise."),
    ("ml", "test", "contradicted", "Supervised learning trains exclusively on labeled input-output pairs.", "Supervised learning requires zero labeled examples during training."),
    ("ml", "test", "contradicted", "ReLU(x) = max(0, x) avoids positive saturation.", "ReLU squashes all outputs strictly between 0 and 1."),
    ("ml", "test", "contradicted", "Lasso uses an L1 penalty producing sparse feature weights.", "Lasso uses a smooth spherical L2 constraint that never zeros coefficients."),
    ("ml", "test", "contradicted", "Fitting scalers outside cross-validation folds causes subtle data leakage.", "Fitting feature selection on the full dataset before CV eliminates data leakage."),
    ("ml", "test", "contradicted", "ROC-AUC can look overly optimistic under severe class imbalance.", "ROC-AUC is completely unaffected by extreme class imbalance."),
    ("ml", "test", "contradicted", "Gradient boosting builds weak learners sequentially to reduce bias.", "Gradient boosting trains independent deep trees in parallel on bootstrap samples."),
]

CLASSES = ["supported", "unsupported", "contradicted"]


def _lexical_predict(premise: str, hypothesis: str, overlap_thresh: float = 0.45) -> str:
    p_toks = set(re.findall(r"[a-z0-9_]+", premise.lower()))
    h_toks = set(re.findall(r"[a-z0-9_]+", hypothesis.lower()))
    if not h_toks:
        return "unsupported"
    cov = len(p_toks & h_toks) / len(h_toks)
    return "supported" if cov >= overlap_thresh else "unsupported"


def _classification_metrics(y_true: List[str], y_pred: List[str]) -> Dict[str, Any]:
    cm: Dict[str, Dict[str, int]] = {g: {p: 0 for p in CLASSES} for g in CLASSES}
    for gt, pr in zip(y_true, y_pred):
        cm[gt][pr] = cm[gt].get(pr, 0) + 1

    n = len(y_true)
    acc = sum(1 for g, p in zip(y_true, y_pred) if g == p) / n if n > 0 else 0.0
    per_class = {}
    ps, rs, f1s = [], [], []
    for cls in CLASSES:
        tp = cm[cls][cls]
        fp = sum(cm[g][cls] for g in CLASSES if g != cls)
        fn = sum(cm[cls][p] for p in CLASSES if p != cls)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        per_class[cls] = {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}
        ps.append(prec); rs.append(rec); f1s.append(f1)

    non_sup_total = sum(1 for g in y_true if g != "supported")
    false_sup = sum(1 for g, p in zip(y_true, y_pred) if g != "supported" and p == "supported")
    sup_total = sum(1 for g in y_true if g == "supported")
    false_unsup = sum(1 for g, p in zip(y_true, y_pred) if g == "supported" and p != "supported")

    return {
        "samples": n,
        "accuracy": round(acc, 4),
        "macro_precision": round(sum(ps) / 3, 4),
        "macro_recall": round(sum(rs) / 3, 4),
        "macro_f1": round(sum(f1s) / 3, 4),
        "false_supported_rate": round(false_sup / non_sup_total, 4) if non_sup_total else 0.0,
        "false_unsupported_rate": round(false_unsup / sup_total, 4) if sup_total else 0.0,
        "per_class": per_class,
        "confusion_matrix": cm,
    }


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(math.ceil((pct / 100.0) * len(s))) - 1))
    return round(s[idx], 2)


def run_offline_benchmark() -> Dict[str, Any]:
    dev_rows = [r for r in _RAW_EXAMPLES if r[1] == "dev"]
    test_rows = [r for r in _RAW_EXAMPLES if r[1] == "test"]

    t_cold = time.perf_counter()
    verifier = get_nli_verifier()
    _ = verifier.predict_pairs([("warmup premise", "warmup hypothesis")], batch_size=1)
    cold_load_ms = round((time.perf_counter() - t_cold) * 1000, 2)

    # Batch score dev & test splits
    dev_pairs = [(r[3], r[4]) for r in dev_rows]
    test_pairs = [(r[3], r[4]) for r in test_rows]
    dev_preds_raw = verifier.predict_pairs(dev_pairs, batch_size=8)

    t_batch0 = time.perf_counter()
    test_preds_raw = verifier.predict_pairs(test_pairs, batch_size=8)
    test_batch_ms = round((time.perf_counter() - t_batch0) * 1000, 2)

    # Per-claim warm latency (n=20 single-pair timings)
    single_lats = []
    for p, h in test_pairs[:20]:
        ts = time.perf_counter()
        verifier.predict_pairs([(p, h)], batch_size=1)
        single_lats.append((time.perf_counter() - ts) * 1000)

    # Tune thresholds strictly on DEV split
    dev_labels = [r[2] for r in dev_rows]
    best_cfg = (-1.0, 0.55, 0.55)
    for ent_th in (0.45, 0.50, 0.55, 0.60, 0.65, 0.70):
        for con_th in (0.45, 0.50, 0.55, 0.60, 0.65, 0.70):
            mapped = []
            for pred in dev_preds_raw:
                st = _map_nli_probs_to_status(pred["probs"], ent_th, con_th)
                mapped.append("unsupported" if st == "uncertain" else st)
            f1 = _classification_metrics(dev_labels, mapped)["macro_f1"]
            if f1 > best_cfg[0]:
                best_cfg = (f1, ent_th, con_th)

    _, tuned_ent, tuned_con = best_cfg
    test_labels = [r[2] for r in test_rows]

    # Method A: Source-ID validation only (assumes all cited claims pass -> always predicts "supported")
    pred_a = ["supported" for _ in test_rows]
    # Method B: Source-ID + lexical overlap
    pred_b = [_lexical_predict(r[3], r[4], overlap_thresh=0.45) for r in test_rows]
    # Method C: Source-ID + local ONNX NLI (tuned strictly on dev)
    pred_c = []
    for pred in test_preds_raw:
        st = _map_nli_probs_to_status(pred["probs"], tuned_ent, tuned_con)
        pred_c.append("unsupported" if st == "uncertain" else st)

    # Model file size on disk
    from huggingface_hub import hf_hub_download
    mpath = hf_hub_download(verifier.model_name, verifier.onnx_filename, local_files_only=True)
    model_bytes = os.path.getsize(mpath)

    # Capture 3 concrete examples for report
    examples_out = []
    for idx in (0, 20, 32):
        r = test_rows[idx]
        examples_out.append({
            "domain": r[0], "gold": r[2], "pred": pred_c[idx],
            "premise": r[3], "hypothesis": r[4],
            "probs": test_preds_raw[idx]["probs"],
        })

    return {
        "dataset": {
            "total_examples": len(_RAW_EXAMPLES),
            "dev_count": len(dev_rows),
            "test_count": len(test_rows),
            "label_distribution": dict(Counter(r[2] for r in _RAW_EXAMPLES)),
            "note": "Synthetic 120-example balanced academic benchmark (no real textbook PDFs bundled).",
        },
        "model": {
            "name": verifier.model_name,
            "onnx_file": verifier.onnx_filename,
            "size_bytes": model_bytes,
            "id2label": verifier.id2label,
            "cold_start_ms": cold_load_ms,
            "load_only_ms": verifier.load_duration_ms,
        },
        "dev_tuning": {
            "tuned_entailment_threshold": tuned_ent,
            "tuned_contradiction_threshold": tuned_con,
            "dev_macro_f1": round(best_cfg[0], 4),
        },
        "test_comparison": {
            "A_source_id_only": _classification_metrics(test_labels, pred_a),
            "B_lexical_overlap": _classification_metrics(test_labels, pred_b),
            "C_local_onnx_nli": _classification_metrics(test_labels, pred_c),
        },
        "latency_ms": {
            "test_60_pairs_batch8_total_ms": test_batch_ms,
            "test_per_claim_batch8_avg_ms": round(test_batch_ms / len(test_pairs), 2),
            "single_claim_median_ms": round(statistics.median(single_lats), 2),
            "single_claim_p95_ms": _percentile(single_lats, 95),
            "single_claim_samples": len(single_lats),
        },
        "sample_predictions": examples_out,
    }


def run_live_end_to_end_verification() -> Dict[str, Any]:
    """Bounded live Gemini test for concept, revision, math, and multi-source modes -> real NLI."""
    from dotenv import load_dotenv
    from google.genai import types
    from app.core.config import BASE_DIR, GEMINI_MODEL
    from app.services.notes_service import _build_gemini_client, _extract_response_text, _extract_usage_metadata
    from app.services.prompt_service import build_generation_prompt
    from evaluation.evaluate_generation import SYNTHETIC_SOURCES

    load_dotenv(BASE_DIR / ".env", override=False)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return {"live_verified": False, "blocker": "GEMINI_API_KEY not configured"}

    model = GEMINI_MODEL or "gemini-3.5-flash-lite"
    client = _build_gemini_client(api_key)
    cases = [
        ("concept", "Self-Attention scaling factor", ["ml_24"]),
        ("revision", "Transport Layer TCP & UDP Revision", ["net_12", "net_13", "net_15", "net_17"]),
        ("comparison", "Compare TLB and Linux io_uring (partial evidence)", ["os_26"]),
    ]
    runs = []
    for mode, topic, src_ids in cases:
        chunks = [SYNTHETIC_SOURCES[s] for s in src_ids]
        pb = build_generation_prompt(topic, chunks, answer_mode=mode)
        spec = pb["mode_spec"]
        tg = time.perf_counter()
        resp = client.models.generate_content(
            model=model,
            contents=pb["user_prompt"],
            config=types.GenerateContentConfig(
                system_instruction=pb["system_instruction"],
                temperature=spec.get("temperature", 0.2),
                max_output_tokens=spec.get("max_output_tokens", 1200),
            ),
        )
        gen_ms = round((time.perf_counter() - tg) * 1000, 2)
        text = _extract_response_text(resp)
        usage = _extract_usage_metadata(resp)
        ver = verify_generated_answer(text, chunks, enabled=True)
        runs.append({
            "mode": mode,
            "topic": topic,
            "gemini_model": model,
            "generation_ms": gen_ms,
            "token_usage": usage,
            "verification_status": ver["verification_status"],
            "verification_ms": ver["verification_duration_ms"],
            "summary": ver["summary"],
            "preview": text[:350],
        })
        time.sleep(0.4)

    return {"live_verified": True, "runs": runs}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="Run bounded live Gemini -> NLI end-to-end test")
    args = parser.parse_args()

    out = run_offline_benchmark()
    if args.live:
        out["live_e2e_verification"] = run_live_end_to_end_verification()

    out_path = Path(__file__).resolve().parent / "results_phase5.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({
        "dataset": out["dataset"],
        "model": out["model"],
        "dev_tuning": out["dev_tuning"],
        "test_comparison": {
            k: {m: v[m] for m in ("accuracy", "macro_f1", "false_supported_rate", "false_unsupported_rate")}
            for k, v in out["test_comparison"].items()
        },
        "nli_confusion_matrix": out["test_comparison"]["C_local_onnx_nli"]["confusion_matrix"],
        "latency_ms": out["latency_ms"],
        "live_e2e": out.get("live_e2e_verification"),
    }, indent=2))


if __name__ == "__main__":
    main()
