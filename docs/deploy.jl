# Publishing is separate from validation. CI calls this only after all test and
# documentation gates pass, with the inspected HTML artifact in docs/build:
# - on a master push, for /dev/;
# - on a release tag push vX.Y.Z, after scripts/release_docs_check.py has passed,
#   for /vX.Y.Z/, which also moves /stable/ and /vX.Y/ to the newest release.
# Documenter's GitHub Actions configuration selects the folder from GITHUB_REF and
# regenerates versions.js and the version links from the folders on gh-pages; it
# does not remove /dev/, previews/ or older version folders.
#
# A local dry run sets PB_DOCS_DRY_RUN_REPO to an existing local Git repository
# with a gh-pages branch (for example a bare copy of the published one) and the
# variables of the simulated event, e.g. for a release tag
#   GITHUB_REPOSITORY=mlakolar/ProximalBase.jl GITHUB_EVENT_NAME=push
#   GITHUB_REF=refs/tags/v0.6.0 GITHUB_ACTOR=dry-run GITHUB_TOKEN=unused
# with DOCUMENTER_KEY unset. The deployment decision is made as in CI, but the
# result is pushed to that repository and no commit status is posted. A dry run
# is refused inside GitHub Actions and when the event variables are missing.
using Documenter

struct LocalDryRun <: Documenter.DeployConfig
    ci::Documenter.GitHubActions
    url::String
end
Documenter.deploy_folder(c::LocalDryRun; kwargs...) = Documenter.deploy_folder(c.ci; kwargs...)
Documenter.authentication_method(::LocalDryRun) = Documenter.HTTPS
Documenter.authenticated_repo_url(c::LocalDryRun) = c.url
Documenter.post_status(::LocalDryRun; kwargs...) = nothing

# Documenter runs Git in a temporary directory, so the target is made absolute.
const DRY_RUN_REPO = let path = get(ENV, "PB_DOCS_DRY_RUN_REPO", "")
    isempty(path) ? path : abspath(path)
end
if !isempty(DRY_RUN_REPO)
    get(ENV, "GITHUB_ACTIONS", "") == "true" && error("PB_DOCS_DRY_RUN_REPO is refused in GitHub Actions")
    isdir(DRY_RUN_REPO) || error("PB_DOCS_DRY_RUN_REPO must be an existing local directory: $DRY_RUN_REPO")
    for name in ("GITHUB_REPOSITORY", "GITHUB_EVENT_NAME", "GITHUB_REF", "GITHUB_ACTOR", "GITHUB_TOKEN")
        isempty(get(ENV, name, "")) && error("a dry run needs $name of the simulated event")
    end
    haskey(ENV, "DOCUMENTER_KEY") && error("unset DOCUMENTER_KEY for a dry run")
end

deploydocs(;
    root=@__DIR__,
    target="build",
    repo="github.com/mlakolar/ProximalBase.jl.git",
    devbranch="master",
    push_preview=false,
    deploy_config=isempty(DRY_RUN_REPO) ? Documenter.GitHubActions() :
                  LocalDryRun(Documenter.GitHubActions(), DRY_RUN_REPO),
)
