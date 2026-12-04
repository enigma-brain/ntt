// NTT chart palette. Single source of truth for every data-encoding color on the site.
// Each entry is c(lightHex, darkHex). Keys are stable ids used across pages; do not rename keys.
// Edit values here only; the app core (main chunk) imports this module and pages read it via usePalette().
//
// Three color roles, the same on every page:
//   DATA     blue   recorded spikes, datasets and held-out tiers. The blue half of the "Sage horizon" colormap
//                   (#0e1a31 -> #2b4872 -> #7c9fc4), extended toward the surface.
//   TOKENS   green  tokens, reconstructions and score magnitude: the poster green of the UI tokens
//                   (--royal #3e9a85, --royal-deep #1f5e50). Continuous and discrete tokens are two greens.
//   FAMILIES        tokenizer families: colors sampled from across the attached colormaps, so that similar
//                   families get similar colors and different groups get different hues:
//                     convolutional, single-neuron   Conv-VAE coral, Conv-discrete dark red ("Red horizon")
//                     transformer, single-neuron     Transformer-VQ indigo ("Indigo hour")
//                     LDNS, population               LDNS teal, LDNS-Perceiver light teal ("Low tide")
//                     wavelet, population            Wavelet-FSQ mauve ("Indigo hour")
//                     training-free baselines        PCA yellow-olive, Compressed sensing olive ("Yuzu grove")
//                   The Poisson baseline is a neutral reference ("Cedar smoke"), not a family hue.
//                   Each color is a position on its colormap, chosen so that every pair of families differs by at
//                   least about 12 OKLab units in the light theme and 10 in the dark theme (surfaces #ffffff and
//                   #0f1430), and stays clear of the token green and the data blue.
//
// Eight categories are more than color alone can separate for every reader (the closest pairs drop to about
// 6 units under red-green color-blindness), so every chart that colors by family keeps its legend and names the
// family in the tooltip.
const c = (light, dark) => ({ light, dark });
export const
  // Identity of a tokenizer family (similar families share a hue; the Poisson baseline is neutral).
  tokenizerFamilies = {
    "conv-vae": c("#de6f75", "#e79199"), //          "Red horizon" 56% / 66%
    "conv-discrete": c("#62221d", "#b04344"), //     "Red horizon" 20% / 40%
    "transformer-vq": c("#534a7a", "#735f8e"), //    "Indigo hour" 33% / 45%
    ldns: c("#3b727a", "#4c8187"), //                "Low tide" 52% / 45%
    "perceiver-ldns": c("#76a4a2", "#aac4bb"), //    "Low tide" 30% / 12%
    "wavelet-fsq": c("#9a789a", "#ae859c"), //       "Indigo hour" 57% / 63%
    pca: c("#abb05d", "#d4cc7a"), //                 "Yuzu grove" 66% / 45%
    "compressed-sensing": c("#798947", "#a8ae5c"), // "Yuzu grove" 88% / 68%
    "poisson-baseline": c("#685b50", "#a09487"), //  "Cedar smoke" 50% / 75%, neutral
  },
  // Token type: two greens that also differ clearly in lightness (readable in grayscale and under color-blindness).
  bottleneck = { discrete: c("#1b5246", "#c6e7dc"), continuous: c("#5da895", "#3d9884") },
  // Identity of a dataset: steps of the data blue in corpus order. Bars and rows always carry the dataset name.
  datasets = {
    ibl: c("#21385b", "#cbd9e9"),
    "allen-visual-behavior": c("#29456d", "#b9cce1"),
    "allen-visual-coding": c("#35527c", "#a8bfd8"),
    c4: c("#416089", "#96b2d0"),
    "churchland-2012": c("#4e6e97", "#85a5c8"),
    "flint-2012": c("#5c7ca4", "#7698be"),
    "odoherty-2017": c("#6a8bb2", "#6a8bb2"),
    "perich-2018": c("#779ac0", "#5d7ea6"),
    "cowley-2023": c("#89a9ca", "#517199"),
    "wingert-2026": c("#9db7d4", "#45658d"),
  },
  // Held-out tiers are ordered (time < session < subject < source): the data blue, light to deep.
  tiers = {
    xT: c("#9db7d4", "#3e5c85"),
    xS: c("#7396bb", "#5e80a7"),
    xSub: c("#4e6e96", "#88a8ca"),
    xSrc: c("#2b4872", "#c3d3e5"),
  },
  // Reference marks that are not a tokenizer: recorded data is drawn in the data blue.
  reference = { recording: c("#2b4872", "#a9c1d9") },
  // Magnitude: the token green; "more" is always further from the surface.
  sequential = {
    light: ["#e9f3f0","#bcdad1","#8ec1b2","#5da895","#378d79","#286f5f","#1b5246"],
    dark: ["#16323e","#1d534c","#2b7564","#3c9782","#62b7a2","#9bd4c3","#d7eee6"],
  },
  // Polarity: the warm side of the family colormap below, data blue above, neutral gray at the midpoint.
  diverging = {
    light: ["#914f2e","#d2a18b","#edd8ce","#e9eaf0","#b6cadf","#5c7da4","#2B4872"],
    dark: ["#d89d76","#996952","#503f44","#333a5c","#385680","#6d8fb6","#bacde1"],
  };
// Status only (never reused as a categorical slot); matches the UI tokens --good / --warn / --bad.
export const status = {
  good: c("#17755a", "#5cc7a4"),
  warn: c("#8f6412", "#e3b75c"),
  bad: c("#9c2338", "#f08c9d"),
};
