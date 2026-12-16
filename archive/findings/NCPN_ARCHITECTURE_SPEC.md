# NCPN: Master Architecture Specification

**Neuromodulated Core-Periphery Network (NCPN)**  
*Frozen Source of Truth — Differentiable, Self-Optimizing Adaptive Compute System*

The NCPN abandons the monolithic, always-on deep learning paradigm. It achieves true conditional compute by separating fast, cheap reflexes from slow, expensive reasoning, governed dynamically by mathematical uncertainty and differentiable associative memory.

---

## I. The Structural Modules

The architecture consists of five distinct, differentiable mathematical modules.

### 1. The Periphery (The Fast Path / Manas)

- **Structure:** A shallow encoder network acting as an L1 Cache.
- **Function:** Handles trivial, high-frequency inputs with near-zero FLOPs and detects Out-Of-Distribution (OOD) uncertainty.
- **Mechanic:** It uses a Multi-Signal Latent Surprise Metric ($H$) to avoid over-confident hallucination. It combines latent reconstruction error with predictive entropy:
$$H(x) = \alpha \| \mathbf{z}_t - \mathbf{\hat{z}}_t \|_2^2 + \beta H_{\text{entropy}}$$

### 2. The Tensor Binding Matrix (Ahamkara)

- **Structure:** A Hyperdimensional Computing (HDC) mapping layer.
- **Function:** Solves the "Feature Soup" binding problem before data hits the deep reasoning layers.
- **Mechanic:** Uses Role-Filler Tensor Binding to fuse parallel, multi-modal sensory inputs into a single, cohesive state vector ($\mathbf{s}_t$) without expanding memory dimensionality.
$$\mathbf{s}_t = \sum_{i} (\mathbf{Role}_i \otimes \mathbf{Filler}_i)$$

### 3. The Compute Gate & Topology (The Neuromodulator / Emitter)

- **Structure:** A differentiable routing controller acting over a learned 2D latent spatial manifold.
- **Function:** Determines exactly when and where to activate the expensive deep layers.
- **Mechanic:** Converts the Surprise Metric ($H$) into a continuous gating scalar ($g$). The gating signal is diffused spatially using a 2D Gaussian convolution mask.
$$g = \sigma(W_{\text{gate}} \cdot H(x) - \tau)$$

### 4. The Deep Cortex (The Heavy Path / Buddhi)

- **Structure:** A Recurrent State Space Model (SSM) or Recurrent Transformer Block.
- **Function:** The active reasoning engine. It holds zero permanent context and is mathematically asleep by default.
- **Mechanic:** Compute scales conditionally based on the gate $g$. If $g \approx 0$, the GPU skips the deep computation entirely.
$$h_t = h_{t-1} + (g \cdot \text{DeepBlock}(h_{t-1}))$$

### 5. The Static Memory Bank (Chitta)

- **Structure:** A Continuous Modern Hopfield Network (Dense Associative Memory).
- **Function:** The decoupled, read-only permanent context store. Prevents catastrophic forgetting.
- **Mechanic:** The Deep Cortex queries this static matrix using continuous attractor dynamics and energy-based attention.
$$\mathbf{Memory\_Output} = \text{softmax}(\beta \mathbf{s}_t \mathbf{M}^T)\mathbf{M}$$

---

## II. The Execution Lifecycles

The network operates in strictly separated temporal states to balance inference speed with long-term knowledge retention.

| State | Condition | Active Modules | Process Flow |
| :--- | :--- | :--- | :--- |
| **State 1: Fast Inference** | Low Uncertainty ($H < \tau$) | Periphery Only | Input $\to$ Periphery $\to$ Final Output. The gate $g$ remains closed. Cortex draws 0 FLOPs. |
| **State 2: Deep Inference** | High Uncertainty ($H > \tau$) | All Modules | Input $\to$ Periphery $\to$ Gate opens ($g \approx 1$) $\to$ Binding Matrix $\to$ Cortex $\to$ Hopfield Query $\to$ Final Output. |
| **State 3: Offline Dreaming** | Intermittent (Training only) | Core + Periphery | Halts external input. Cortex acts as a Teacher, distilling recent complex reasoning into the shallow Periphery. |

---

## III. The Optimization Objectives (Loss Functions)

The system does not use a single global loss function. It uses targeted mathematical pressures to force spatial clustering, compute efficiency, and knowledge distillation.

### 1. The Waking Objective (Efficiency Penalty)

During active inference, the network minimizes prediction error while aggressively penalizing the gate for opening, forcing the network to prefer the shallow path.

$$\mathcal{L}_{\text{waking}} = \text{CrossEntropy}(y_{\text{final}}, y_{\text{true}}) + \lambda \sum g$$

### 2. The Topological Objective (Latent SOM Stabilization)

To ensure the 2D spatial diffusion is mathematically useful, modules frequently co-activated are pulled together in latent space, while a repulsion term prevents all coordinates from collapsing into a single point.

$$\mathcal{L}_{\text{topology}} = \sum_{i,j} A_{i,j} \| \mathbf{p}_i - \mathbf{p}_j \|_2^2 + \sum_{i \neq j} \frac{1}{\| \mathbf{p}_i - \mathbf{p}_j \|_2^2 + \epsilon}$$

### 3. The Dreaming Objective (Intermediate Distillation)

During offline consolidation, the network compresses expensive logic into cheap reflexes. To prevent the Periphery from learning statistical shortcuts, it must match both the logits (KL Divergence) and the internal latent structure of the Deep Core.

$$\mathcal{L}_{\text{dream}} = D_{\text{KL}}(P_{\text{Core}} \parallel P_{\text{Periphery}}) + \lambda \| h_{\text{core}} - h_{\text{periphery}} \|_2^2$$
