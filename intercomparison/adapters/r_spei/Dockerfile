# R SPEI 1.8.1 for the intercomparison harness (REFIMPL-13, issue 1615).
#
#   docker build -t climate-indices-intercomparison-r-spei:1.8.1 intercomparison/adapters/r_spei
#
# The adapter runs it with `--network none`, no capabilities and no new privileges; compute.R is mounted from the
# repository, not baked in.
# The base image is pinned by digest (the manifest list of rocker/r-ver:4.6.2, looked up 2026-12-01).
# SPEI is the CRAN tarball of comparators.lock.yaml, hash-checked; CRAN moved 1.8.1 to its Archive
# when 1.9.0 appeared, so the URL here differs from the lock's while the sha256 is the same. Its
# dependencies come from the dated Posit Package Manager snapshot below (rocker/r-ver itself points at
# `latest`); every run records the versions it used (result.json, `software`).
FROM rocker/r-ver:4.6.2@sha256:b344cf44c8cfb787d9e091cb88a9694fbc771e7600edaa7b545030babfc05bf3

USER root
RUN useradd --create-home --uid 10001 rspei && mkdir -p /opt/rlib /work && chown rspei /opt/rlib /work

USER rspei
ENV R_LIBS=/opt/rlib
ENV SNAPSHOT=https://p3m.dev/cran/__linux__/resolute/2026-12-01
RUN set -eu; \
    Rscript -e 'download.file("https://cran.r-project.org/src/contrib/Archive/SPEI/SPEI_1.8.1.tar.gz", "/tmp/SPEI_1.8.1.tar.gz", mode = "wb")'; \
    echo "56cfcf6c7b7dc34fd05aa9cca3ee29d3b0628c82bcde80d6dc1519586483c7f6  /tmp/SPEI_1.8.1.tar.gz" | sha256sum --strict -c -; \
    TAR=internal Rscript -e 'options(repos = c(CRAN = Sys.getenv("SNAPSHOT"))); install.packages("remotes"); remotes::install_local("/tmp/SPEI_1.8.1.tar.gz", upgrade = "never", dependencies = NA)'; \
    rm -f /tmp/SPEI_1.8.1.tar.gz; \
    Rscript -e 'v <- sapply(c("SPEI", "lmom", "TLMoments", "lmomco"), function(p) as.character(packageVersion(p))); \
        stopifnot(v[["SPEI"]] == "1.8.1", v[["lmom"]] == "3.3", v[["TLMoments"]] == "0.7.5.3", v[["lmomco"]] == "2.5.8")'

WORKDIR /work
