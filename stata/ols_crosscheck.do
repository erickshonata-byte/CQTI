* CQTI cross-language check: OLS of y on all other columns (with intercept).
* Usage (batch): stata /e do stata/ols_crosscheck.do <input.csv> <output.csv>
version 18
clear all
set more off
args infile outfile
log using "`outfile'.log", replace text
import delimited using "`infile'", clear varnames(1)
ds y, not
local xs `r(varlist)'
regress y `xs'
matrix b = e(b)
matrix V = e(V)
local k = colsof(b)
postfile h str32 term double estimate double std_error using "`outfile'.dta", replace
local names : colnames b
forvalues j = 1/`k' {
    local nm : word `j' of `names'
    if "`nm'" == "_cons" local nm "const"
    post h ("`nm'") (b[1,`j']) (sqrt(V[`j',`j']))
}
postclose h
use "`outfile'.dta", clear
export delimited using "`outfile'", replace
log close
