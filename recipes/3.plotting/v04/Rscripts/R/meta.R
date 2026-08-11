suppressPackageStartupMessages({
  library(data.table)
  library(here)
})

if (requireNamespace("rstudioapi", quietly = TRUE) && rstudioapi::isAvailable()) {
  RESULTS_PATH <- dirname(rstudioapi::getActiveDocumentContext()$path)
} else {
  RESULTS_PATH <- here("heteropar26", "figures")
}
RESULTS_PATH <- file.path(RESULTS_PATH, "..", "1_raw_data")

RESULTS_PATHS <- c(
  # file.path(RESULTS_PATH, "v01-incomplete", "merged_data.csv")
  # file.path(RESULTS_PATH, "v02-incomplete", "merged_data.csv"),
  # file.path(RESULTS_PATH, "v03-all-wo-acpp-onedpl1550", "merged_data.csv")
  # file.path(RESULTS_PATH, "v04-all-with-icpx-stdpar", "merged_data.csv")
  file.path(RESULTS_PATH, "v05-all-with-icpx-stdpar-fixed", "merged_data.csv")
)

# Allow the input CSV(s) to be supplied from outside (see ../generate_plots.sh),
# so the scripts can be run against any merged_data.csv without editing them.
# Comma-separated for multiple files.
if (nzchar(Sys.getenv("PSTL_BENCH_CSV"))) {
  RESULTS_PATHS <- strsplit(Sys.getenv("PSTL_BENCH_CSV"), ",", fixed = TRUE)[[1]]
}

PRINTABLE_NAMES <- list(
  "na" = "N/A",
  "n/a" = "N/A",
  "v100s" = "NVIDIA Tesla V100S",
  "a100" = "NVIDIA Ampere A100",
  "max1100" = "Intel Max 1100",
  "max1550" = "Intel Max 1550",
  # "acpp" = "AdaptiveCpp",
  "acpp" = "ACPP",
  "dpcpp" = "DPC++",
  "nvhpc" = "NVHPC",
  "icpx" = "ICPX",
  "cuda" = "CUDA",
  "rocm" = "ROCm",
  "l0" = "Level Zero",
  "USM_shared" = "Shared",
  "persistent_buffer" = "Buffer",
  "sycl" = "SYCL",
  "stdpar" = "stdpar",
  "onedpl" = "oneDPL",
  "intel" = "Intel",
  "nvidia" = "NVIDIA",
  "amd" = "AMD"
)

CONFIG_COLOR <- c(
  "NVHPC, stdpar (UM)" = "#00680c",
  "ACPP, stdpar (USM)" = "#d60000",
  "ICPX, stdpar (USM)" = "#9e00a1",
  "ACPP, SYCL (Buffer)" = "#ff8c00",
  "ACPP, SYCL (Shared)" = "#db7b7b",
  "DPC++, SYCL (Buffer)" = "#2096b4",
  "DPC++, SYCL (Shared)" = "#34269c",
  #
  "Intel Max 1550" = "#34269c",
  "NVIDIA Ampere A100" = "#00680c",
  "NVIDIA Tesla V100S" = "#00d604"
)

# 0 = square, 1 = circle, 2 = triangle up, 5 = diamond, 6 = triangle down
# 15 = square filled, 16 = circle filled, 17 = triangle up filled, 18 = diamond filled
CONFIG_SHAPE <- c(
  "NVHPC, stdpar (UM)" = 15,
  "ACPP, stdpar (USM)" = 15,
  "ICPX, stdpar (USM)" = 15,
  "ACPP, SYCL (Buffer)" = 5,
  "ACPP, SYCL (Shared)" = 16,
  "DPC++, SYCL (Buffer)" = 5,
  "DPC++, SYCL (Shared)" = 16,
  #
  "Intel Max 1550" = 5,
  "NVIDIA Ampere A100" = 15,
  "NVIDIA Tesla V100S" = 15
)

# Device -> Memory bandwidth in GB/s (for throughput calculations)
DEVICE_BANDWIDTH <- list(
  "NVIDIA Tesla V100S" = 1134,
  "NVIDIA Ampere A100" = 1640,
  "Intel Max 1550" = 3276
)

algo_to_tex <- function(algo) {
  return(paste0(r"(\texttt{\detokenize{x::)", algo, r"(}})"))
}

# Read the data
get_benchmark_data <- function() {
  data_list <- lapply(RESULTS_PATHS, fread)
  data <- rbindlist(data_list)

  # Replace the name of the devices
  data[, device_tex := paste0(PRINTABLE_NAMES[device])]

  # Create the 'config' column by concatenating compiler, model, and gpu_memory
  data[, config := paste(PRINTABLE_NAMES[compiler], PRINTABLE_NAMES[model], sep = ", ")]
  data[grepl("SYCL", config), config := paste0(config, " (", PRINTABLE_NAMES[gpu_memory], ")")]
  # For NVHPC, we have UM
  data[grepl("NVHPC", config), config := paste0(config, " (UM)")]
  # For ACPP, we have stdpar (USM)
  data[grepl("ACPP", config) & !grepl("SYCL", config), config := paste0(config, " (USM)")]
  # For ICPX, we have stdpar (USM)
  data[grepl("ICPX", config), config := paste0(config, " (USM)")]

  # Generate facet labels with kernel iterations (if -1, just show algorithm)
  data[, algo_key := ifelse(kernel_its == -1,
    paste0(algorithm),
    paste0(algorithm, ", k = ", kernel_its)
  )]
  # TeXify
  data[, algo_key_tex := ifelse(kernel_its == -1,
    algo_to_tex(algorithm),
    paste0(algo_to_tex(algorithm), r"(, $k = )", kernel_its, r"($)")
  )]

  return(data)
}

# add plot style
custom_theme <-
  theme_bw(base_family = "serif") +
  theme(
    panel.grid.major     = element_line(color = "grey88", linewidth = 0.5),
    panel.grid.minor     = element_line(color = "grey90", linewidth = 0.3, linetype = "dashed"),
    panel.border         = element_rect(color = "grey40", fill = NA, linewidth = 0.7),
    strip.background     = element_rect(fill = "grey95", color = "grey40", linewidth = 0.7),
    strip.text           = element_text(face = "bold", size = 9, family = "serif"),
    axis.ticks           = element_line(color = "grey40"),
    legend.position      = "top",
    legend.margin        = margin(1, 1, 1, 1),
    legend.background    = element_rect(fill = "white", color = "grey80", linewidth = 0.3),
    legend.title         = element_blank(),
    legend.key.height    = unit(0.28, "cm"),
    legend.key.width     = unit(0.45, "cm"),
    legend.spacing.y     = unit(0.03, "cm"),
    legend.spacing.x     = unit(0.08, "cm"),
  )

# Custom formatters for time and throughput axes
# Helper function to format microseconds into readable units
# x is in us, matching the `time_us` column of merged_data.csv that every time
# plot maps to y.  Previously this function declared its input as ns while all
# callers passed us, so every tick label came out 1000x too small (the tick
# printed "100 ns" was really 100 us).  Convert to ns up front and keep the
# rest of the ladder unchanged.
time_formatter <- function(x_us) {
  x_ns <- x_us * 1000
  ifelse(x_ns < 1000, paste0(x_ns, " ns"),
    ifelse(x_ns < 1000000, paste0(x_ns / 1000, " us"),
      ifelse(x_ns < 1000000000, paste0(x_ns / 1000000, " ms"),
        paste0(x_ns / 1000000000, " s")
      )
    )
  )
}

throughput_formatter <- function(x_gbs) {
  ifelse(x_gbs < 1, paste0(x_gbs * 1000, " MB/s"),
    ifelse(x_gbs < 1000, paste0(x_gbs, " GB/s"),
      paste0(x_gbs / 1000, " TB/s")
    )
  )
}

get_panel_rows_cols <- function(n_panels, max_cols = 3) {
  # if it fits in one row, do that, otherwise try to make it as square as possible with a max number of columns≈
  if (n_panels <= max_cols) {
    return(c(1, n_panels))
  } else {
    cols <- min(ceiling(sqrt(n_panels)), max_cols)
    rows <- ceiling(n_panels / cols)
    return(c(rows, cols))
  }
}

# Plot sizes
our_figure_width <- function(panelrows, panelcols, legendrows, legendcols) {
  padding <- 0.5 # for title, white space...
  legend_min_width <- 1.75 * legendcols # assume this per legend column
  per_panel_width <- 1.75
  return(max(legend_min_width, per_panel_width * panelcols + padding))
}

our_figure_height <- function(panelrows, panelcols, legendrows, legendcols) {
  padding <- 0.75 # for title, white space...
  legend_height <- 0.1 * legendrows # assume this per legend row
  per_panel_height <- 1.25
  return(padding + legend_height + per_panel_height * panelrows)
}
