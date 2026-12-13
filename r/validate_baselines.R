# Independent base-R recomputation of the two baseline test scores.
# Run from the project root after the Python --final run: Rscript r/validate_baselines.R
d <- read.csv("data/processed/ae_monthly.csv")
dates <- as.Date(d[[1]])
days <- as.numeric(format(seq(dates[1], by = "month", length.out = length(dates) + 1)[-1] - 1, "%d"))
H <- 6; TEST <- 24
ok <- TRUE
for (col in c("total_attendances", "total_emergency_admissions")) {
  y <- d[[col]]; n <- length(y); rate <- y / days
  res <- NULL
  for (o in (n - TEST):(n - 1)) {
    scale <- mean(abs(diff(rate[1:o], lag = 12)))
    for (h in seq_len(min(H, n - o))) {
      t <- o + h
      f <- c(naive = rate[o], seasonal_naive = rate[t - 12]) * days[t]
      res <- rbind(res, data.frame(model = names(f), ae = abs(f - y[t]),
                                   ape = 100 * abs(f - y[t]) / y[t],
                                   ase = abs(f - y[t]) / (scale * days[t])))
    }
  }
  r <- aggregate(cbind(mape = ape, mase = ase) ~ model, data = res, FUN = mean)
  py <- read.csv(file.path("reports", col, "test_scores.csv"))
  m <- merge(r, py[, c("model", "mape", "mase")], by = "model", suffixes = c("_r", "_py"))
  cat("\n", col, "\n", sep = ""); print(m, digits = 6, row.names = FALSE)
  ok <- ok && nrow(m) == 2 && all(abs(m$mape_r - m$mape_py) < 1e-6, abs(m$mase_r - m$mase_py) < 1e-6)
}
if (!ok) stop("R and Python baseline scores differ")
cat("\nR matches Python for both baselines.\n")
