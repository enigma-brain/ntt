const e = [
    "single_neuron_recon",
    "population_stats",
    "downstream_decoding",
    "downstream_encoding",
    "latent_robustness",
    "generalization",
    "compression",
  ],
  o = {
    single_neuron_recon: "SN recon",
    population_stats: "Pop. stats",
    downstream_decoding: "Decoding",
    downstream_encoding: "Encoding",
    latent_robustness: "Latent rob.",
    generalization: "Generalization",
    compression: "Compression",
  },
  n = {
    single_neuron_recon:
      "Family-weighted mean of normalized single-neuron metrics, each clipped at -1: spike detection, temporal precision, rate and Fano-factor errors, ISI statistics, spike-count correlation, smoothed squared error, binned rate difference, ACG correlation and mutual information. 0 matches the Poisson baseline (for firing-rate error, a reference that gives every neuron its population's mean rate) and 1 is perfect.",
    population_stats:
      "Family-weighted mean of Poisson-normalized population metrics, each clipped at -1: CCG correlation, functional-connectivity F1, participation-ratio error, population coupling and subspace overlap. 0 matches the Poisson baseline and 1 is perfect.",
    downstream_decoding:
      "Mean of two parts: the cursor-velocity R² of a POYO-style decoder trained on the frozen tokens (12 held-out sessions), and the mean R² of two ridge probes for cursor velocity and position.",
    downstream_encoding:
      "Noise-corrected R² of a stimulus-to-response encoding model on the V4 image dataset.",
    latent_robustness:
      "Mean of up to four parts: population and single-neuron RSA (negative values count as 0), the soft retention 1 / (1 + d) under input corruption, and the ACG correlation after latent noise (floored at 0).",
    generalization:
      "Geometric mean of the retention of the reconstruction metrics on the cross-source tier (datasets unseen in training); 1 means no degradation.",
    compression:
      "Input bits over output bits per patch: log2(Δ+1) bits per Δ-ms bin in (1 bit at 1 ms), log2(V) per discrete token or 16 bits per continuous latent dimension out. Above 1 compresses, below 1 expands.",
  };
export { n as C, e as a, o as b };
