const S = [
    "single_neuron_recon",
    "population_stats",
    "downstream_decoding",
    "downstream_encoding",
    "latent_robustness",
    "generalization",
    "compression",
  ],
  _ = {
    single_neuron_recon: "SN reconstruction",
    population_stats: "Population statistics",
    downstream_decoding: "Decoding",
    downstream_encoding: "Encoding",
    latent_robustness: "Latent robustness",
    generalization: "Generalization",
    compression: "Compression",
  },
  z = new Set(["single_neuron_recon", "population_stats"]),
  e = (n, t, s, i, l, c) => ({ id: n, label: t, kind: s, shape: i, params: l, sublabel: c }),
  o = (n, t = {}) => n.slice(1).map((s, i) => ({ from: n[i], to: s, label: t[`${n[i]}>${s}`] })),
  r = [
    {
      id: "rfsq",
      label: "rFSQ",
      blurb:
        "Residual finite-scalar quantization: four FSQ stages with levels [8, 5, 5, 5] (1,000 codes each) on a 16-dimensional latent, with no auxiliary loss.",
      node: e("q", "rFSQ ×4", "latent", "16-d → 4 × 10 bits", {
        quantizer: "ResidualFSQ (vector-quantize-pytorch)",
        stages: 4,
        levels: "[8, 5, 5, 5]",
        "codes per stage": 1e3,
        quantize_dropout: "true",
        "aux loss": "none (straight-through)",
      }),
    },
    {
      id: "fsq",
      label: "FSQ",
      blurb:
        "Finite-scalar quantization bounds every latent dimension and rounds it to a few levels, so the codebook is an implicit lattice and needs no auxiliary loss.",
      node: e("q", "FSQ", "latent", "z → ∏ L_d codes", {
        levels: "[8, 8, 8, 5, 5, 5] (64K codes) or [5] × 8 (~390K codes)",
        "aux loss": "none (straight-through)",
      }),
    },
    {
      id: "vq",
      label: "VQ",
      blurb:
        "Vector quantization: a learned codebook with nearest-neighbor lookup and a commitment loss.",
      node: e("q", "VQ codebook", "latent", "z → argmin ‖z − e_k‖", {
        quantizer: "VQ (VQPT wrapper)",
        loss: "commitment + codebook",
      }),
    },
    {
      id: "lfq",
      label: "LFQ / rLFQ",
      blurb:
        "Lookup-free quantization: each latent dimension becomes a sign bit, so the code index is the binary word itself. The residual variant stacks four stages of 1,024 codes with an entropy loss.",
      node: e("q", "Residual LFQ ×4", "latent", "sign bits, 4 × 10 bits", {
        quantizer: "ResidualLFQ (vector-quantize-pytorch)",
        num_quantizers: 4,
        codebook_size: 1024,
        entropy_loss_weight: 0.1,
        diversity_gamma: 1,
        commitment_loss_weight: 0.25,
        quantize_dropout: "true (cutoff index 1)",
      }),
    },
    {
      id: "bsq",
      label: "BSQ",
      blurb:
        "Binary spherical quantization projects the latent onto the unit sphere and binarizes each coordinate.",
      node: e("q", "BSQ", "latent", "z/‖z‖ → sign, z_dim bits", {
        quantizer: "BSQBottleneck (native)",
        bits: "8, 16 or 32",
        gamma: 1,
        zeta: 0,
        inv_temperature: 100,
      }),
    },
    {
      id: "rvq",
      label: "RVQ",
      blurb:
        "Residual vector quantization: a cascade of VQ codebooks, each quantizing the residual of the previous one.",
      node: e("q", "Residual VQ", "latent", "Q cascaded codebooks", {
        quantizer: "ResidualVQ (VQPT wrapper)",
        loss: "commitment per stage",
      }),
    },
    {
      id: "grouped",
      label: "GRFSQ / GRLFQ",
      blurb:
        "Grouped residual quantizers split the latent dimensions into groups, each with its own residual FSQ or LFQ stack.",
      node: e("q", "Grouped residual", "latent", "groups × residual stages", {
        quantizer: "GroupedResidualFSQ / GroupedResidualLFQ (VQPT)",
      }),
    },
  ];
function a() {
  return [
    e("in", "Binary spikes", "input", "1 × 100 per token (1 ms)", {
      input: "one neuron, {0,1} bins at 1 ms",
      "training window": "1 s (10 tokens)",
      "neuron axis": "batch dimension (k_n = 1, depthwise)",
    }),
    e("patch", "Patchify", "op", "25 × 4", {
      temporal_patch_size: "25 ms",
      "bins → channels": "25 bins fold into channels",
    }),
    e("enc", "Stem + res. stages", "block", "256 × 1", {
      stem: "1×1 conv, 64",
      "stage 1": "res. block ×2, 64; conv k = 2, stride 2",
      "stage 2": "res. block ×2, 128; conv k = 2, stride 2",
      "stage 3": "res. block ×2, 256",
      norm: "RMSNorm",
      activation: "SiLU",
      causal: "non-causal in the reported models",
      "stage shortcut": "Wan2.2-style",
    }),
    e("head", "Middle + head", "block", "to bottleneck", {
      middle: "res. block ×2, 256 (no attention, attn_levels = [])",
      head: "RMSNorm, SiLU, 1×1 conv",
    }),
  ];
}
function d(n, t, s) {
  return [
    e("dec", "Decoder (mirror)", "block", "64 × 4", {
      stem: "1×1 conv, 32 (lightdec: dec_dim 32)",
      middle: "res. block ×2",
      "up 1": "res. block ×2; 2× upsample, conv k = 2",
      "up 2": "res. block ×2; 2× upsample, conv k = 2",
      "stage 3": "res. block ×2, 32",
    }),
    e("dhead", "Head + unpatchify", "block", "1 × 100 logits", {
      head: "RMSNorm, SiLU, 1×1 conv → 25 channels",
      unpatchify: "25 × 4 → 1 × 100",
    }),
    e("out", n, "output", t, s),
  ];
}
function u(n) {
  const t = [
    ...a(),
    e("z", "Token z (VAE)", "latent", "16-d per 100 ms", {
      posterior: "N(μ, diag σ²), μ and log σ² heads (2D channels)",
      inference: "posterior mean",
      D: 16,
      "tokens per 1 s window": 10,
      "bins per token": 100,
    }),
    ...d("Sigmoid → p̂", "[0, 1]^100 per token", {
      output: "Bernoulli probabilities per bin",
    }),
    e("lrec", "BCE", "loss", void 0, {
      loss: "binary cross-entropy, mean over bins",
      target: "the input bins",
    }),
    e("lz", "KL β + SIGReg", "loss", void 0, {
      "KL weight": "0 → 1e-6, cyclical linear annealing (4 cycles)",
      "SIGReg weight": "1e-2",
      "SIGReg projections": 256,
      "SIGReg knots": "17 on [0, 3]",
    }),
  ];
  return {
    layout: n.layout,
    title: "Conv-VAE",
    nodes: t,
    edges: [
      ...o(["in", "patch", "enc", "head", "z", "dec", "dhead", "out"]),
      { from: "out", to: "lrec" },
      { from: "z", to: "lz", dashed: !0 },
    ],
    groups: [
      { id: "g-enc", label: "Encoder", nodes: ["patch", "enc", "head"] },
      { id: "g-bn", label: "Bottleneck", nodes: ["z"] },
      { id: "g-dec", label: "Decoder", nodes: ["dec", "dhead"] },
    ],
  };
}
function p(n) {
  const t = r.find((i) => i.id === (n.bottleneck ?? "rfsq")) ?? r[0],
    s = [
      ...a(),
      t.node,
      ...d("Sigmoid → p̂", "[0, 1]^100 per token", { output: "Bernoulli probabilities per bin" }),
      e("lrec", "BCE", "loss", void 0, {
        loss: "binary cross-entropy",
        target: "the input bins",
      }),
      e("lq", "Quantizer loss", "loss", void 0, {
        "FSQ / rFSQ": "none (straight-through)",
        "VQ / RVQ": "commitment (+ codebook)",
        LFQ: "entropy loss (0.1) + commitment (0.25)",
        BSQ: "entropy × ζ",
      }),
    ];
  return {
    layout: n.layout,
    title: "Conv-discrete",
    nodes: s,
    edges: [
      ...o(["in", "patch", "enc", "head", "q", "dec", "dhead", "out"]),
      { from: "out", to: "lrec" },
      { from: "q", to: "lq", dashed: !0 },
    ],
    groups: [
      { id: "g-enc", label: "Encoder", nodes: ["patch", "enc", "head"] },
      { id: "g-bn", label: "Bottleneck", nodes: ["q"] },
      { id: "g-dec", label: "Decoder", nodes: ["dec", "dhead"] },
    ],
  };
}
function h(n) {
  const t = [
    e("in", "Binary spikes", "input", "[B·N, T, 1]", {
      input: "one neuron at a time, {0,1} bins at 1 ms",
      window: "variable 0.1–2 s in training (UniformDist), 1 s at evaluation",
      "neuron axis": "batch dimension",
    }),
    e("patch", "Patchify + linear", "op", "[B·N, T/100, 256]", {
      patch_length: "100 bins (100 ms per token)",
      embed_dim: 256,
    }),
    e("enc", "Causal transformer", "block", "[B·N, T/100, 256]", {
      num_encoder_layers: 3,
      num_heads: 4,
      "positional encoding": "RoPE",
      causal: "true",
      "population context (optional)":
        "num_population_layers > 0: attention across neurons, no positional encoding; 2 layers in the reported model",
    }),
    e("q", "VQ codebook", "latent", "token id per 100 ms", {
      bottleneck_type: "vq",
      ema_decay: 0.99,
      commitment_weight: 0.5,
      entropy_weight: 0.5,
      orthogonality_weight: 0.1,
      dead_code_threshold: 1,
    }),
    e("dec", "Transformer decoder", "block", "[B·N, T, 1] logits", {
      num_decoder_layers: 3,
      decoder_causal: "false",
      "un-patchify": "256 → 100 bins",
    }),
    e("out", "Sigmoid → Bernoulli", "output", "{0,1} per bin", {
      output_activation: "sigmoid",
      reconstruct_sample: "bernoulli",
    }),
    e("lrec", "BCE", "loss", void 0, { loss: "binary cross-entropy on the bins" }),
    e("lar", "AR regularizer", "loss", void 0, {
      module: "ARRegularizer (causal transformer layer + vocab head)",
      ar_weight: 0.5,
      ar_horizon: 4,
    }),
    e("lq", "VQ losses", "loss", void 0, {
      commitment: 0.5,
      entropy: 0.5,
      orthogonality: 0.1,
      codebook: "EMA update",
    }),
  ];
  return {
    layout: n.layout,
    title: "Transformer-VQ",
    nodes: t,
    edges: [
      ...o(["in", "patch", "enc", "q", "dec", "out"]),
      { from: "out", to: "lrec" },
      { from: "q", to: "lar", dashed: !0 },
      { from: "q", to: "lq", dashed: !0 },
    ],
    groups: [
      { id: "g-enc", label: "Encoder", nodes: ["patch", "enc"] },
      { id: "g-bn", label: "Bottleneck", nodes: ["q"] },
      { id: "g-dec", label: "Decoder", nodes: ["dec"] },
    ],
  };
}
function b(n) {
  const t = [
    e("in", "Spike counts", "input", "N × 400 (10 ms)", {
      window: "4 s",
      bin: "10 ms",
      "time bins": 400,
      "neuron count": "variable (packed batches)",
      masking: "50% of real neurons hidden from the encoder",
    }),
    e("emb", "NuCLR embeddings", "frozen", "N × 256", {
      source: "binned-deep NuCLR model, frozen",
      d_embed: 256,
      role: "neuron identity and session context",
    }),
    e("proj", "Embedding projector", "op", "N × 224", {
      hidden_dim: 224,
      "per-neuron input": "count + embedding → C",
    }),
    e("nblk", "Neuron-space blocks ×3", "block", "[B·L, N, 224]", {
      blocks: 3,
      "neuron mixer": "self-attention over neurons at each time bin (7 heads)",
      "time mixer": "bidirectional S4 (FFTConv) along time",
      mlp: "ChannelMLP",
    }),
    e("cross", "Perceiver cross-attention", "op", "8 latent queries", {
      latent_tokens: 8,
      queries: "learned latent_queries (M × C)",
      "keys / values": "the visible neurons, per time bin",
    }),
    e("mblk", "Latent-space block ×1", "block", "[B·L, 8, 224]", {
      blocks: 1,
      mixers: "attention across latent tokens + S4 along time",
    }),
    e("z", "Latent tokens", "latent", "8 × 8 per 10 ms bin", {
      "bottleneck dim": 8,
      "latent values per bin": 64,
      "per 4 s window": "400 × 64",
    }),
    e("dec", "Decoder blocks ×5", "block", "[B·L, N, 224]", {
      blocks: 5,
      queries: "neuron queries initialized from the NuCLR embeddings",
      "cross-attention": "queries attend back to the 8 latent tokens at each bin",
    }),
    e("out", "Softplus → Poisson rates", "output", "N × 400 rates", {
      output: "non-negative rates; sampled to spikes for reconstruction metrics",
    }),
    e("lrec", "Poisson NLL", "loss", void 0, {
      loss: "Poisson NLL over all valid real-neuron bins (masked and visible)",
    }),
    e("lz", "SIGReg + curvature", "loss", void 0, {
      "SIGReg weight": "1e-6",
      "curvature penalty": "second order, lag 1, weight 1e-4",
      "temporal masking": "disabled",
    }),
  ];
  return {
    layout: n.layout,
    title: "LDNS-Perceiver",
    nodes: t,
    edges: [
      ...o(["in", "proj", "nblk", "cross", "mblk", "z", "dec", "out"]),
      { from: "emb", to: "proj" },
      { from: "emb", to: "dec", dashed: !0, label: "queries" },
      { from: "out", to: "lrec" },
      { from: "z", to: "lz", dashed: !0 },
    ],
    groups: [
      { id: "g-enc", label: "Encoder", nodes: ["proj", "nblk", "cross", "mblk"] },
      { id: "g-bn", label: "Bottleneck", nodes: ["z"] },
      { id: "g-dec", label: "Decoder", nodes: ["dec"] },
    ],
  };
}
function g(n) {
  const t = [
    e("in", "Spike counts", "input", "[1, 32, 1000]", {
      window: "1 s at 1 ms",
      neurons: "fixed N = 32",
      "treated as": "single-channel image (H = N, W = T)",
    }),
    e("dwt", "Wavelet patcher (db4)", "op", "[8, 8, 500]", {
      wavelet: "db4 (Daubechies-4)",
      patch_h: 4,
      patch_w: 2,
      levels: "log2(4) = 2 along neurons, log2(2) = 1 along time",
      boundary: "symmetric extension (perfect reconstruction)",
    }),
    e("enc", "Encoder2D stages ×3", "block", "[64, 1, 500]", {
      channels: 64,
      channels_mult: "[1, 2, 2] → widths [64, 128, 128]",
      num_res_blocks: 2,
      "neuron-axis downsamples": "3 (stride-2 causal Conv2d, one per stage)",
      "time-axis downsamples": "0 beyond the wavelet",
      "mid blocks": 2,
      norm: "GroupNorm per time column",
      activation: "Swish",
      causality: "strict along time inside the conv stack",
    }),
    e("q", "FSQ bottleneck", "latent", "[500, 1] × 10 bits", {
      quantizer: "FSQ, single stage, two latent dimensions",
      levels: "[32, 32] (1,024 codes)",
      "bits per position": 10,
      z_channels: 64,
      "aux loss": "none (straight-through)",
      "Wavelet-AE": "same encoder and decoder, unquantized bottleneck with 4 latent channels",
    }),
    e("dec", "Decoder2D (mirror)", "block", "[8, 8, 500]", {
      "mid blocks": 2,
      "up stages": "3, reversed widths, 3 residual blocks each",
      upsample: "repeat-interleave + causal Conv2d",
    }),
    e("idwt", "Inverse DWT unpatcher", "op", "[1, 32, 1000]", {
      "inverse wavelet": "db4, symmetric mode",
      trimming: "if the reconstruction overshoots the support",
    }),
    e("out", "Softplus → Poisson rates", "output", "32 × 1000 rates", { floor: "1e-8" }),
    e("lrec", "Poisson NLL", "loss", void 0, {
      loss: "Poisson NLL between rates and binned counts",
      "latent regularization": "none",
    }),
  ];
  return {
    layout: n.layout,
    title: "Wavelet-FSQ",
    nodes: t,
    edges: [...o(["in", "dwt", "enc", "q", "dec", "idwt", "out"]), { from: "out", to: "lrec" }],
    groups: [
      { id: "g-enc", label: "Encoder", nodes: ["dwt", "enc"] },
      { id: "g-bn", label: "Bottleneck", nodes: ["q"] },
      { id: "g-dec", label: "Decoder", nodes: ["dec", "idwt"] },
    ],
  };
}
function v(n) {
  const t = [
    e("in", "Spike counts", "input", "128 × 250 (10 ms)", {
      n_neurons: 128,
      window: "2.5 s (250 bins)",
      bin: "10 ms",
    }),
    e("lin", "Linear in", "op", "256 × 250", { hidden_dim: 256 }),
    e("enc", "S4 autoencoder blocks ×6", "block", "256 × 250", {
      num_encoder_blocks: 6,
      "time mixer": "S4 FFTConv (causal by default)",
      mlp: "2 linear layers with GELU",
      bidirectional: "false",
    }),
    e("z", "Latent", "latent", "32 × 250", {
      latent_dim: 32,
      "time resolution": "kept (one latent vector per 10 ms bin)",
      "neuron axis": "compressed into the latent channels",
    }),
    e("dec", "Decoder", "block", "128 × 250", {
      num_decoder_blocks: 2,
      "stage 2 option": "spike-history adapter (disabled)",
    }),
    e("out", "Softplus → Poisson rates", "output", "128 × 250 rates", {}),
    e("lrec", "Poisson NLL", "loss", void 0, { loss: "Poisson NLL between rates and counts" }),
    e("lz", "Latent regularizers", "loss", void 0, {
      "latent L2 (latent_beta)": "1e-3 (config)",
      "temporal difference (latent_td_beta, k)": "0.02, k = 5 (config)",
      "SIGReg variant": "ldns_sigreg.yaml (off by default)",
    }),
  ];
  return {
    layout: n.layout,
    title: "LDNS autoencoder",
    nodes: t,
    edges: [
      ...o(["in", "lin", "enc", "z", "dec", "out"]),
      { from: "out", to: "lrec" },
      { from: "z", to: "lz", dashed: !0 },
    ],
    groups: [
      { id: "g-enc", label: "Encoder", nodes: ["lin", "enc"] },
      { id: "g-bn", label: "Bottleneck", nodes: ["z"] },
      { id: "g-dec", label: "Decoder", nodes: ["dec"] },
    ],
  };
}
function f(n) {
  const t = [
    e("in", "Count window", "input", "x ∈ Z^1000", {
      window: "1 s at 1 ms (T = 1000)",
      "per neuron": "independent; the same W is shared across units",
    }),
    e("center", "Subtract mean μ", "op", "x − μ", {
      μ: "running mean over the first training epoch (float64)",
    }),
    e("W", "Project W", "frozen", "z = (x − μ) W", {
      W: "top-k eigenvectors of the empirical covariance (torch.linalg.eigh)",
      fit: "closed form after epoch 1, then frozen",
      "trainable parameters": "none",
    }),
    e("z", "Latent z", "latent", "k values per neuron per 1 s", {
      k: "1 or 10 components per 1 s window",
      "time axis": "none in the latent",
    }),
    e("WT", "Back-project Wᵀ + μ", "op", "x̂ = z Wᵀ + μ", {}),
    e("out", "Clamp → rates", "output", "x̂ ∈ [ε, ∞)^1000", {
      ε: "1e-8",
      "observation model": "Poisson (for the NLL at evaluation)",
      softplus: "deliberately not applied",
    }),
  ];
  return {
    layout: n.layout,
    title: "PCA baseline",
    nodes: t,
    edges: o(["in", "center", "W", "z", "WT", "out"]),
    groups: [
      { id: "g-enc", label: "Encoder", nodes: ["center", "W"] },
      { id: "g-bn", label: "Latent", nodes: ["z"] },
      { id: "g-dec", label: "Decoder", nodes: ["WT"] },
    ],
  };
}
function w(n) {
  const t = [
    e("in", "Count window", "input", "x ∈ Z^100", {
      window: "100 ms at 1 ms (T = 100)",
      "per neuron": "independent; one matrix shared across units",
    }),
    e("A", "Sensing matrix A", "frozen", "y = A x, A ∈ R^{m×100}", {
      gaussian: "A_ij ~ N(0, 1/m), fixed seed (random_seed 0)",
      sinusoidal: "sin/cos pairs at ω_k = b^{-2k/m}, b = 1e4, 1/√m scaling",
      m: "20 per 100 ms window (100 per 1 s window), implied by the compression ratios at 16 bits per value",
      trainable: "false",
    }),
    e("z", "Measurements y", "latent", "m values per neuron per 100 ms", {}),
    e("fista", "FISTA decoder", "op", "non-negative LASSO", {
      iterations: "K = 500",
      "step size": "1 / λ_max(A Aᵀ)",
      λ: "α · ‖Aᵀ y‖_∞, α = 0.01",
      momentum: "Nesterov",
      "non-negativity": "max(· − ηλ, 0)",
    }),
    e("out", "Round → counts", "output", "x̂ ∈ Z^100", { rounding: "nearest non-negative integer" }),
  ];
  return {
    layout: n.layout,
    title: "Compressed Sensing",
    nodes: t,
    edges: o(["in", "A", "z", "fista", "out"]),
    groups: [
      { id: "g-enc", label: "Encoder", nodes: ["A"] },
      { id: "g-bn", label: "Latent", nodes: ["z"] },
      { id: "g-dec", label: "Decoder", nodes: ["fista"] },
    ],
  };
}
function k(n) {
  const t = [
    e("in", "Count window", "input", "x ∈ Z^T (1 ms)", { bin: "1 ms", "per neuron": "independent" }),
    e("rate", "Rate per chunk", "op", "λ̂ = Σ x / Δr", {
      "rate_estimation_bin_ms (Δr)": "10 ms in the paper",
      chunks: "T' = ⌊T / r⌋, r = Δr / Δ",
    }),
    e("z", "Rates", "latent", "[T', U] Hz", {
      "learnable parameters": "none",
      "cross-neuron mixing": "none",
    }),
    e("expand", "Repeat → μ_t", "op", "μ_t = λ̂ · Δ", {}),
    e("out", "Poisson draw", "output", "x̃_t ~ Poisson(μ_t)", {
      seed: 42,
      "expected count per chunk": "matched to the observed count",
    }),
  ];
  return {
    layout: n.layout,
    title: "Poisson baseline",
    nodes: t,
    edges: o(["in", "rate", "z", "expand", "out"]),
    groups: [
      { id: "g-enc", label: "Encoder", nodes: ["rate"] },
      { id: "g-bn", label: "Latent", nodes: ["z"] },
      { id: "g-dec", label: "Decoder", nodes: ["expand"] },
    ],
  };
}
/* One entry per family: title, one sentence (the line in the family's disclosure row on the Tokenizers page),
   the idea in two or three sentences, the block diagram and the name of the family's interactive demo. */
const N = {
  "conv-vae": {
    slug: "conv-vae",
    title: "Conv-VAE",
    lede: "A convolutional VAE that encodes each neuron independently: 100 ms of spikes become one 16-dimensional continuous token.",
    idea: [
      "Encodes each unit's 1 ms binary spike train independently with shared weights, so it accepts any number of neurons.",
      "The encoder folds 25 ms of bins into channels and runs three residual stages, and a mirrored decoder returns a spiking probability for every 1 ms bin.",
      "Trained with binary cross-entropy, a small KL weight, and SIGReg.",
    ],
    arch: u,
  },
  "conv-discrete": {
    slug: "conv-discrete",
    title: "Conv-discrete",
    lede: "The encoder and decoder of the Conv-VAE with a discrete quantizer bottleneck: each 100 ms of one neuron becomes one or several code indices.",
    idea: [
      "Every discrete single-neuron tokenizer shares the convolutional encoder and decoder of the Conv-VAE and differs only in the bottleneck.",
      "Table 2 reports Conv-RFSQ: four residual FSQ stages with levels [8, 5, 5, 5] on a 16-dimensional latent. Trained with binary cross-entropy and no auxiliary quantizer loss.",
    ],
    arch: p,
    bottleneckOptions: r.map((n) => ({ id: n.id, label: n.label })),
  },
  "transformer-vq": {
    slug: "transformer-vq",
    title: "Transformer-VQ",
    lede: "A causal transformer that turns 100 ms patches of one neuron into codebook ids; in the reported model two cross-neuron attention layers make each token depend on the other recorded units.",
    idea: [
      "The tokenizer follows CalM: it cuts a neuron's 1 ms binary spike train into 100-bin patches and embeds each patch, and a causal transformer encoder processes the patch sequence.",
      "A vector-quantization codebook maps every patch to one code id, and a next-token head keeps the code sequence predictable.",
      "A non-causal transformer decoder maps the codes back to a spiking probability per bin.",
    ],
    arch: h,
  },
  "perceiver-ldns": {
    slug: "perceiver-ldns",
    title: "LDNS-Perceiver",
    lede: "The continuous population tokenizer: Perceiver cross-attention extends LDNS-style autoencoding to variable populations.",
    idea: [
      "LDNS-Perceiver keeps the core of LDNS (a Poisson observation model, time-aligned continuous latents and S4 temporal mixing) and replaces its fixed-neuron autoencoder with a Perceiver-style architecture.",
      "Each recorded unit has a frozen 256-dimensional NuCLR embedding, so the same model can process sessions with different sets of neurons.",
      "Cross-attention with eight learned queries compresses the population to eight latent tokens per 10 ms bin, and the decoder attends back from one query per neuron to return firing rates.",
    ],
    arch: b,
  },
  "wavelet-fsq": {
    slug: "wavelet-fsq",
    title: "Wavelet-FSQ",
    lede: "A discrete population tokenizer: a wavelet-patched 2-D convolutional model with a single-stage FSQ bottleneck. It encodes 32 neurons jointly.",
    idea: [
      "Treats each 1 s window of 1 ms-binned spikes from a fixed population of 32 neurons as a single-channel image of shape (32, 1000).",
      "A two-dimensional wavelet patcher and a three-stage convolutional encoder collapse the neuron axis and leave 500 latent positions per second.",
      "FSQ with two latent dimensions of 32 levels each (levels [32, 32], 1,024 codes) gives 10 bits per position with no auxiliary loss, and a mirrored decoder returns Poisson rates.",
      "Wavelet-AE, its continuous counterpart, uses the same encoder and decoder with an unquantized bottleneck of four latent channels.",
    ],
    arch: g,
  },
  ldns: {
    slug: "ldns",
    title: "LDNS autoencoder",
    lede: "Fixed-population S4 autoencoder from LDNS, extended to variable populations by LDNS-Perceiver.",
    idea: [
      "LDNS (latent diffusion for neural spiking data) pairs an S4-based autoencoder with a diffusion model; only the autoencoder is used here.",
      "It takes a fixed set of 128 neurons as 2.5 s windows of spike counts in 10 ms bins, mixes along time with six S4 blocks (hidden width 256), and compresses the neuron axis into 32 latent channels while keeping the time axis.",
      "A two-block decoder returns Poisson firing rates; training adds an L2 and a temporal-difference penalty on the latents.",
    ],
    arch: v,
  },
  pca: {
    slug: "pca",
    title: "PCA baseline",
    lede: "Training-free linear baseline that projects 1 s of one neuron onto its top-k temporal principal components.",
    idea: [
      "For each neuron independently, the baseline projects a 1 s window of 1 ms-binned counts onto the top-k eigenvectors of the empirical temporal covariance, fit in closed form and then frozen.",
      "The first component is flat (the mean rate) and the following ones are sinusoids of increasing frequency.",
      "The spectrum is heavy-tailed, so k = 1 or k = 10 keeps only the slowest modes.",
    ],
    arch: f,
    extra: "pca",
  },
  "compressed-sensing": {
    slug: "compressed-sensing",
    title: "Compressed Sensing",
    lede: "Training-free baseline using a fixed random sensing matrix and sparse-recovery decoding.",
    idea: [
      "Encoding is one linear map per neuron, y = A x, with a sensing matrix A shared across all neurons.",
      "Decoding solves a non-negative LASSO with FISTA and rounds to integer spike counts.",
      "Because 1 ms spike trains are sparse, random projections are informative; any downstream signal comes purely from spike sparsity and the random projection.",
    ],
    arch: w,
    extra: "cs",
  },
  "poisson-baseline": {
    slug: "poisson-baseline",
    title: "Poisson baseline",
    lede: "Reference floor (score 0): estimates per-neuron firing rates in 10 ms bins and resamples independent Poisson spikes.",
    idea: [
      "Estimates per-neuron rates in 10 ms bins and draws independent Poisson spikes.",
      "Expected counts per bin match the recording, but the resampling destroys millisecond timing, bursts and cross-neuron correlations.",
      "Reconstruction metrics are normalized against this floor (0 = Poisson, 1 = perfect).",
    ],
    arch: k,
    extra: "poisson",
  },
};
export { _ as C, r as D, N as F, z as P, S as a };
