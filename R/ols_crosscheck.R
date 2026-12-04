# CQTI cross-language check: OLS of y on all other columns (with intercept), base R only.
# Usage: Rscript --vanilla R/ols_crosscheck.R <input.csv> <output.csv> <log>
args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 3) stop("usage: ols_crosscheck.R <input.csv> <output.csv> <log>")
log_con <- file(args[3], open = "wt")
sink(log_con, type = "output")
set.seed(20261204)  # no randomness used; set for convention
d <- read.csv(args[1])
fit <- lm(y ~ ., data = d)
s <- summary(fit)$coefficients
out <- data.frame(term = rownames(s), estimate = s[, 1], std_error = s[, 2], row.names = NULL)
out$term[out$term == "(Intercept)"] <- "const"
write.csv(out, args[2], row.names = FALSE)
print(summary(fit))
cat("R version:", R.version.string, "\n")
sink(type = "output")
close(log_con)
