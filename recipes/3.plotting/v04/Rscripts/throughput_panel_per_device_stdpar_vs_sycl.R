#!/usr/bin/env Rscript

# 1. Faster Loading & Silent Options
options(
  # tikzMetricsDictionary = "./tikz_metrics",
  # tikzCheckPkg = FALSE,
  # tikzTestPath = FALSE,
  readr.show_col_types = FALSE
)

suppressPackageStartupMessages({
  # library(readr)
  library(data.table) # Significantly faster than readr
  library(dplyr)
  library(tidyr)
  library(stringr)
  library(ggsci)
  library(ggplot2)
  library(tikzDevice)
  library(here)
  library(latex2exp)
})

# This runs automatically when the script finishes or errors out
on.exit({
  while (!is.null(dev.list())) dev.off()
  if (!interactive()) quit(save = "no", status = 0)
})

# Get the path of this file
if (requireNamespace("rstudioapi", quietly = TRUE) && rstudioapi::isAvailable()) {
  script_dir <- dirname(rstudioapi::getActiveDocumentContext()$path)
} else {
  script_dir <- if (nzchar(Sys.getenv("PSTL_RSCRIPTS_DIR"))) Sys.getenv("PSTL_RSCRIPTS_DIR") else here("heteropar26", "figures")
}

# print(paste("Script directory:", script_dir))

# Load meta information (paths, constants, etc.)
source(file.path(script_dir, "R/meta.R"))

# ------------------------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------------------------
out_dir <- file.path(Sys.getenv("PSTL_OUT_DIR", unset = script_dir), "plots_throughput_per_device_stdpar_vs_sycl")
if (!dir.exists(out_dir)) {
  dir.create(out_dir)
}

# if an argument is provided, use it as algorithm
argsordefault <- function(args, index, default) {
  if (length(args) >= index) {
    return(args[index])
  } else {
    return(default)
  }
}

args <- commandArgs(trailingOnly = TRUE)
ALGORITHM <- argsordefault(args, 1, "find")
DATA_TYPE <- argsordefault(args, 2, "float")
K_IT <- as.integer(argsordefault(args, 3, -1))

if (K_IT > 0) {
  out_pdf <- file.path(out_dir, paste0(ALGORITHM, "_", DATA_TYPE, "_k", K_IT, "_R.pdf"))
  out_tex <- file.path(out_dir, paste0(ALGORITHM, "_", DATA_TYPE, "_k", K_IT, ".tex"))
} else {
  out_pdf <- file.path(out_dir, paste0(ALGORITHM, "_", DATA_TYPE, "_R.pdf"))
  out_tex <- file.path(out_dir, paste0(ALGORITHM, "_", DATA_TYPE, ".tex"))
}

# ------------------------------------------------------------------------------
# LOAD AND PREPARE DATA
# ------------------------------------------------------------------------------

data <- get_benchmark_data()

data <- data[
  (config %like% "stdpar") |
    (compiler == "dpcpp" & config %like% "SYCL" & config %like% "Buffer")
]

# Print column names
# print(colnames(data))

# Get unique lists of algorithms, data types, compilers, etc.
# kernel_its	algorithm	datatype	problemsize	vendor	device	compiler	model	sycllib	engine	memory	dtype	numa	machine	device_long	device_type	backend	gpu_memory	k_it	time_us	throughput_gbs	special_id	env_variant	runtime
algorithms <- unique(data$algorithm)
data_types <- unique(data$datatype)
vendors <- unique(data$vendor)
devices <- unique(data$device)
compilers <- unique(data$compiler)
models <- unique(data$model)
sycllibs <- unique(data$sycllib)
engines <- unique(data$engine)
memory_types <- unique(data$memory)
machines <- unique(data$machine)
device_types <- unique(data$device_type)
backends <- unique(data$backend)
gpu_memories <- unique(data$gpu_memory)


# ------------------------------------------------------------------------------
# PLOT
# ------------------------------------------------------------------------------

# Filter data for the specific algorithm, data type, and kernel iterations
plot_data <- data[
  device_type == "gpu" &
    algorithm == ALGORITHM &
    datatype == DATA_TYPE &
    (kernel_its == K_IT | K_IT == -1)
]

# One panel per device
MAX_PANEL_COLS <- 3

panel_rows_cols <- get_panel_rows_cols(length(unique(plot_data$device)), MAX_PANEL_COLS)
panel_rows <- panel_rows_cols[1]
panel_cols <- panel_rows_cols[2]

MAX_LEGEND_NCOLS <- 3

n_legends <- length(unique(plot_data$config))
legend_cols <- min(n_legends, MAX_LEGEND_NCOLS)
legend_rows <- ceiling(n_legends / legend_cols)

all_configs <- unique(plot_data$config)
# sort all_configs as in CONFIG_COLOR
all_configs <- all_configs[order(match(all_configs, names(CONFIG_COLOR)))]

# For each key, plot lines (x = problemsize, y = throughput_gbs)
p <- ggplot(plot_data, aes(x = problemsize, y = throughput_gbs, color = config, shape = config, group = config)) +
  geom_line() +
  geom_point() +
  # Facet by device (one panel per device)
  facet_wrap(~device_tex, ncol = panel_cols, nrow = panel_rows) +
  scale_color_manual(values = CONFIG_COLOR, limits = all_configs) +
  scale_shape_manual(values = CONFIG_SHAPE, limits = all_configs) +
  scale_x_continuous(trans = "log2", labels = scales::label_log(2)) +
  scale_y_log10(labels = throughput_formatter) +
  labs(
    x = "Size [#Elements]",
    y = "Throughput",
    color = NULL, shape = NULL
  ) +
  guides(
    color = guide_legend(title = NULL, ncol = legend_cols),
    shape = guide_legend(title = NULL, ncol = legend_cols)
  ) +
  custom_theme

# Add a horizontal lines for the devices' theoretical memory bandwidths
devices <- unique(plot_data$device_tex)
bandwidths <- DEVICE_BANDWIDTH[devices]
p <- p + geom_hline(data = data.frame(device_tex = devices, bandwidth = unlist(bandwidths)),
  aes(yintercept = bandwidth),
  linetype = "dashed", color = "black"
)
  # Add a ytick at the memory bandwidth line
  # scale_y_log10(labels = throughput_formatter, breaks = function(x) c(scales::log_breaks()(x), mem_bandwidth))

print(p)


# # ------------------------------------------------------------------------------
# # SAVE
# # ------------------------------------------------------------------------------

# remove title for saving (info already in filename)
p <- p + labs(title = NULL)

FIGURE_WIDTH <- our_figure_width(panelrows = panel_rows, panelcols = panel_cols, legendrows = legend_rows, legendcols = legend_cols)
FIGURE_HEIGHT <- our_figure_height(panelrows = panel_rows, panelcols = panel_cols, legendrows = legend_rows, legendcols = legend_cols)

ggsave(out_pdf, p, width = FIGURE_WIDTH, height = FIGURE_HEIGHT, dpi = 220)
message("Saved: ", out_pdf)

# Replace the facet by the TeXified version for the .tex output
p <- p +
  # Fix the axis labels to use TeX as well
  labs(
    x = r"(Size [\#Elements])",
    y = r"(Throughput)"
  )

tikz(out_tex,
  width = FIGURE_WIDTH, height = FIGURE_HEIGHT,
  sanitize = FALSE,
  standAlone = TRUE,
  documentDeclaration = "\\documentclass[runningheads]{llncs}",
  packages = c(
    "\\usepackage{tikz}",
    "\\usepackage[active,tightpage,psfixbb]{preview}",
    "\\PreviewEnvironment{pgfpicture}",
    "\\setlength\\PreviewBorder{0pt}"
  )
)
print(p)

dev.off()
message("Saved: ", out_tex)
