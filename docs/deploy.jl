# Publishing is separate from validation. CI calls this only after all test and
# documentation gates pass, with the inspected HTML artifact in docs/build:
# - on a master push, for /dev/;
# - on a release tag push vX.Y.Z, after scripts/release_docs_check.py has passed,
#   for /vX.Y.Z/, which also moves /stable/ and /vX.Y/ to the newest release.
# Documenter's GitHub Actions configuration selects the folder from GITHUB_REF and
# regenerates versions.js and the version links from the folders on gh-pages; it
# does not remove /dev/, previews/ or older version folders.
#
# A dry run sets PB_DOCS_DRY_RUN_REPO to a local Git repository with a gh-pages
# branch (for example a clone of the published one). The same deployment decision
# is made from the same environment variables, but the result is pushed to that
# repository and no commit status is posted.
using Documenter

struct LocalDryRun <: Documenter.DeployConfig
    ci::Documenter.GitHubActions
    url::String
end
Documenter.deploy_folder(c::LocalDryRun; kwargs...) = Documenter.deploy_folder(c.ci; kwargs...)
Documenter.authentication_method(::LocalDryRun) = Documenter.HTTPS
Documenter.authenticated_repo_url(c::LocalDryRun) = c.url
Documenter.post_status(::LocalDryRun; kwargs...) = nothing

const DRY_RUN_REPO = get(ENV, "PB_DOCS_DRY_RUN_REPO", "")

deploydocs(;
    root=@__DIR__,
    target="build",
    repo="github.com/mlakolar/ProximalBase.jl.git",
    devbranch="master",
    push_preview=false,
    deploy_config=isempty(DRY_RUN_REPO) ? Documenter.GitHubActions() :
                  LocalDryRun(Documenter.GitHubActions(), DRY_RUN_REPO),
)
