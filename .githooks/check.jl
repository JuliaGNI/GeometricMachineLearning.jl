# The checks of the shared hooks and of CI that read a diff. Canonical copy: githooks/check.jl of
# the harness. Installed beside pre-commit.jl into each repository's .githooks/ by harness githooks
# — edit the canonical copy and re-run the installer, never the copy in a repository.
#
#   julia --startup-file=no check.jl staged              the staged diff against HEAD
#   julia --startup-file=no check.jl range BASE HEAD     the diff of BASE...HEAD
#
# The pre-commit hook runs the stages of `staged`, and the `static` job of CI.yml runs those of
# `range` on the diff of a pull request. Each stage has a severity per diff:
#
#   stage       staged   range
#   changelog   —        BLOCKS   a change of src/, ext/ or Project.toml needs an entry; `changelog`
#   tense       WARNS    BLOCKS   an added line that dates a text; see `tense`
#   format      —        BLOCKS   a .jl file that the diff adds or changes is formatted; `format`
#
# The pre-commit hook checks the formatting of the staged files in a stage of its own, so `staged`
# runs no `format` stage. Exit 1 when a stage that blocks fails, 2 for a call that names no diff,
# else 0. No stage reads the working tree: each reads the files of the commit, or of the index for
# `staged`.
#
# Included rather than run as the program file, this file defines its functions and runs nothing.

using TOML

const RED, YELLOW, GREEN, DIM, NC = "\e[0;31m", "\e[0;33m", "\e[0;32m", "\e[2m", "\e[0m"

"The `lines` joined, each indented by four spaces."
indent(lines) = join(("    " * l for l in lines), "\n")

"""
A diff that the stages read: `args` select it for `git diff`, and `tree` names the tree of its
new side for `git show <tree>:<path>`, "" for the index. `base` and `head` are the commits of a
range, `nothing` for the staged diff.
"""
struct Diff
    args::Vector{String}
    tree::String
    base::Union{Nothing, String}
    head::Union{Nothing, String}
end

"The staged diff against HEAD."
staged_diff() = Diff(["--cached"], "", nothing, nothing)

"""
The diff of `base...head`: what `head` changes since its merge base with `base`, which is the
`base` of the result. Without a merge base, `base` stays, and the stages fail on the diff.
"""
function range_diff(base, head)
    fork = git("merge-base", base, head)
    return Diff(["$base...$head"], head, fork === nothing ? base : String(strip(fork)), head)
end

"""
The stdout of `git <args>`, or `nothing` when git exits with an error. No external diff program,
textconv driver or pager runs, and the diff options of the environment are dropped, so the
repository's configuration does not change what a stage reads.
"""
function git(args...)
    cmd = addenv(
        `git -c core.quotePath=false --no-pager $args`, "GIT_DIFF_OPTS" => nothing,
        "GIT_ICASE_PATHSPECS" => nothing, "GIT_GLOB_PATHSPECS" => nothing,
        "GIT_EXTERNAL_DIFF" => nothing)
    out = IOBuffer()
    p = run(pipeline(ignorestatus(cmd); stdout = out, stderr = devnull))
    return success(p) ? String(take!(out)) : nothing
end

"The text of `path` on the new side of `d`, or `nothing` when that side has no such file."
show_new(d::Diff, path) = git("show", "$(d.tree):$path")

"The text of `path` in the base commit of the range `d`, or `nothing` when it has no such file."
show_base(d::Diff, path) = git("show", "$(d.base):$path")

"""
The (status, path) pairs of the files that `d` changes, a rename as a deletion and an addition, or
`nothing` when git fails.
"""
function changed(d::Diff)
    out = git("diff", "--name-status", "-z", "--no-renames", d.args..., "--")
    out === nothing && return nothing
    fields = split(out, '\0'; keepempty = false)
    return [(String(fields[i]), String(fields[i + 1])) for i in 1:2:(length(fields) - 1)]
end

"""
Decode a C-quoted path as emitted by `git diff` (enclosed in `"` with C escapes and 3-digit octal
byte escapes). Return `s` unchanged when it is not quoted.
"""
function unquote_git_path(s::AbstractString)
    (startswith(s, '"') && endswith(s, '"') && ncodeunits(s) >= 2) || return String(s)
    bytes = UInt8[]
    i, n = 2, ncodeunits(s)
    while i < n
        c = codeunit(s, i)
        if c != UInt8('\\')
            push!(bytes, c)
            i += 1
        else
            i += 1
            i < n || break
            e = codeunit(s, i)
            if UInt8('0') <= e <= UInt8('7') && i + 2 < n &&
               UInt8('0') <= codeunit(s, i + 1) <= UInt8('7') &&
               UInt8('0') <= codeunit(s, i + 2) <= UInt8('7')
                b = ((e - UInt8('0')) << 6) | ((codeunit(s, i + 1) - UInt8('0')) << 3) |
                    (codeunit(s, i + 2) - UInt8('0'))
                push!(bytes, b)
                i += 3
            else
                push!(bytes,
                    e == UInt8('a') ? UInt8('\a') :
                    e == UInt8('b') ? UInt8('\b') :
                    e == UInt8('f') ? UInt8('\f') :
                    e == UInt8('n') ? UInt8('\n') :
                    e == UInt8('r') ? UInt8('\r') :
                    e == UInt8('t') ? UInt8('\t') :
                    e == UInt8('v') ? UInt8('\v') : e)
                i += 1
            end
        end
    end
    return String(bytes)
end

"""
The lines, counted from 1, that `d` adds to each file, by the file's new path: one range per hunk,
from the `+c,d` side of each hunk header of `git diff -U0 -M`. A pure rename adds no line.
Git-quoted headers are decoded, and explicit `a/` and `b/` prefixes are passed so `diff.noprefix`
does not hide paths. `nothing` when git fails.
"""
function added_lines(d::Diff)
    out = git(
        "diff", "-U0", "-M", "--no-color", "--no-ext-diff", "--no-textconv", "--text",
        "--src-prefix=a/", "--dst-prefix=b/", "--inter-hunk-context=0", d.args..., "--")
    out === nothing && return nothing
    added = Dict{String, Vector{UnitRange{Int}}}()
    path = nothing
    in_header = false
    for line in eachline(IOBuffer(out))
        if startswith(line, "diff --git ")
            path = nothing
            in_header = true
        elseif in_header && startswith(line, "+++ ")
            rest = SubString(line, 5)
            # Git appends a trailing tab to unquoted paths that contain spaces.
            endswith(rest, '\t') &&
                (rest = SubString(rest, 1, prevind(rest, lastindex(rest))))
            raw = unquote_git_path(rest)
            path = startswith(raw, "b/") ? raw[3:end] : nothing
            in_header = false
        elseif !in_header && path !== nothing &&
               (m = match(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", line)) !== nothing
            c = parse(Int, m[1])
            push!(get!(added, path, UnitRange{Int}[]), c:(c + (m[2] === nothing ? 1 :
                                                               parse(Int, m[2])) - 1))
        end
    end
    return added
end

# The stage `changelog`.

"The directories whose change needs a CHANGELOG entry; `Project.toml` outside `[compat]` too."
const CODE = ("src/", "ext/")

"Recognised fragment section suffixes for package repositories."
const SECTION_SUFFIXES = (".breaking.md", ".feature.md", ".fix.md", ".changed.md")

"Whether `line` is the heading of a released section, such as `## [0.15.5] — 2026-11-17`."
released(line) = occursin(r"^##\s+\[?v?\d+\.\d+", line)

"Whether `path` is a top-level `changelog.d/*.md` fragment other than `README.md`."
function is_fragment_path(path)
    occursin(r"^changelog\.d/[^/]+\.md$", path) && path != "changelog.d/README.md"
end

"Whether `path` is a valid fragment name (`pkg` requires a non-blank stem before one of `SECTION_SUFFIXES`)."
function valid_fragment_name(path, pkg::Bool)
    is_fragment_path(path) || return false
    pkg || return true
    name = basename(path)
    return any(
        s -> endswith(name, s) && !isempty(strip(chop(name; tail = length(s)))),
        SECTION_SUFFIXES)
end

"Whether `text` is a `Project.toml` naming a package; fails closed (`true`) on invalid UTF-8 or TOML."
function has_package_name(text)
    text === nothing && return false
    isvalid(text) || return true
    parsed = TOML.tryparse(text)
    parsed isa TOML.ParserError && return true
    name = get(parsed, "name", nothing)
    return name isa AbstractString && !isempty(strip(name))
end

"Whether the repository of `d` has a `Project.toml` naming a package."
function is_package(d::Diff)
    has_package_name(show_new(d, "Project.toml")) ||
        has_package_name(show_base(d, "Project.toml"))
end

"Whether the base commit of `d` contains any file under `changelog.d/`."
function has_changelog_dir(d::Diff)
    d.base === nothing && return false
    out = git("ls-tree", "-r", "--name-only", d.base, "--", "changelog.d/")
    return out !== nothing && !isempty(strip(out))
end

"Whether `d` bumps `version` in `Project.toml` to a strictly higher `VersionNumber`."
function version_bumped(d::Diff)
    old, new = show_base(d, "Project.toml"), show_new(d, "Project.toml")
    (old === nothing || new === nothing) && return false
    a, b = TOML.tryparse(old), TOML.tryparse(new)
    (a isa TOML.ParserError || b isa TOML.ParserError) && return false
    va, vb = get(a, "version", nothing), get(b, "version", nothing)
    (va isa AbstractString && vb isa AbstractString) || return false
    na, nb = tryparse(VersionNumber, va), tryparse(VersionNumber, vb)
    return na !== nothing && nb !== nothing && nb > na
end

"Whether `pairs` deletes at least one fragment under `changelog.d/`."
deletes_fragments(pairs) = any(((s, p),) -> s == "D" && is_fragment_path(p), pairs)

"Whether `pairs` touches any file under `CODE`."
touches_code(pairs) = any(((_, p),) -> any(c -> startswith(p, c), CODE), pairs)

"""
Whether `Project.toml` changes in the range `d` outside its `[compat]` table: a file added or
deleted, a file that does not parse, or tables that differ once `compat` is dropped. A bump of a
compatibility bound alone is no change: Dependabot opens such pull requests, and their entry comes
with the release.
"""
function project_changed(d::Diff)
    old, new = show_base(d, "Project.toml"), show_new(d, "Project.toml")
    (old === nothing || new === nothing) && return true
    a, b = TOML.tryparse(old), TOML.tryparse(new)
    (a isa TOML.ParserError || b isa TOML.ParserError) && return true
    delete!(a, "compat")
    delete!(b, "compat")
    return a != b
end

"""
The path that needs a CHANGELOG entry in the range `d`: the first changed path below `src/` or
`ext/`, else `Project.toml` when `project_changed`; `nothing` when none does.
"""
function needs_entry(d::Diff, pairs)
    found = findfirst(((_, p),) -> any(c -> startswith(p, c), CODE), pairs)
    found === nothing || return pairs[found][2]
    any(((_, p),) -> p == "Project.toml", pairs) && project_changed(d) &&
        return "Project.toml"
    return nothing
end

"""
Whether the range `d` records its change: it adds a valid fragment under `changelog.d/`; it adds a
line that is not blank to `CHANGELOG.md` in a section whose heading is no released heading of the
base (allowed only when the base has no `changelog.d/`, or on a release commit); or a commit of
the range has the trailer `Changelog: none`. A line of the preamble above the first `## ` heading,
and an edit of a released section, records nothing.
"""
function recorded(d::Diff, pairs, added)
    pkg = is_package(d)
    any(((s, p),) -> s == "A" && valid_fragment_name(p, pkg), pairs) && return true
    allow_changelog = !has_changelog_dir(d) ||
                      (version_bumped(d) && deletes_fragments(pairs))
    ranges = allow_changelog ? get(added, "CHANGELOG.md", UnitRange{Int}[]) :
             UnitRange{Int}[]
    if !isempty(ranges)
        text = show_new(d, "CHANGELOG.md")
        old = show_base(d, "CHANGELOG.md")
        done = Set(strip(l) for l in split(something(old, ""), '\n') if released(l))
        lines = split(something(text, ""), '\n')
        heading = Vector{Union{Nothing, String}}(nothing, length(lines))
        current = nothing
        for (i, l) in enumerate(lines)
            startswith(l, "## ") && (current = strip(l))
            heading[i] = current
        end
        for r in ranges, i in r

            1 <= i <= length(lines) || continue
            h = heading[i]
            !isempty(strip(lines[i])) && h !== nothing && h ∉ done && return true
        end
    end
    trailers = git(
        "log", "--no-show-signature", "--format=%(trailers:key=Changelog,valueonly)",
        "$(d.base)..$(d.head)")
    trailers === nothing && return false
    return any(l -> lowercase(strip(l)) == "none", split(trailers, '\n'))
end

"""
Stage `changelog`, for a range. In a repository with `changelog.d/`, refuses direct edits to
`CHANGELOG.md` except on release commits (version bump and deleted fragments) or rollup commits
(deleted fragments with no `src/` or `ext/` change), and requires recognised section suffixes for
added fragments when `Project.toml` names a package. A change below `src/` or `ext/`, or of
`Project.toml` outside `[compat]` (`project_changed`), needs a CHANGELOG entry in the same range
(`recorded`). A change of the tests, the docs or the CI alone needs none. Returns whether the
stage passes.
"""
function changelog(d::Diff)
    pairs = changed(d)
    added = added_lines(d)
    if pairs === nothing || added === nothing
        println("$(RED)changelog: FAILED$(NC) — git cannot list the changes of $(only(d.args)).")
        return false
    end
    has_dir = has_changelog_dir(d)
    if has_dir && any(((_, p),) -> p == "CHANGELOG.md", pairs)
        is_release = version_bumped(d) && deletes_fragments(pairs)
        is_rollup = deletes_fragments(pairs) && !touches_code(pairs)
        if !(is_release || is_rollup)
            println(
                "$(RED)changelog: FAILED$(NC) — direct CHANGELOG.md edit in a repository with changelog.d/.",
            )
            println("    Add a fragment under changelog.d/ instead of editing CHANGELOG.md directly;")
            println("    only release commits (version bump and deleted fragments) and rollup commits")
            println("    (deleted fragments with no src/ or ext/ change) may edit CHANGELOG.md.")
            return false
        end
    end
    pkg = is_package(d)
    if pkg
        bad = [p
               for (s, p) in pairs
               if s == "A" && is_fragment_path(p) && !valid_fragment_name(p, true)]
        if !isempty(bad)
            println(
                "$(RED)changelog: FAILED$(NC) — invalid fragment filename `$(first(bad))` in changelog.d/.",
            )
            println("    Package fragments must end with one of: $(join(SECTION_SUFFIXES, ", ")).")
            return false
        end
    end
    path = needs_entry(d, pairs)
    if path === nothing
        println("$(GREEN)changelog: no change below src/ or ext/, nor of Project.toml outside [compat]$(NC)")
        return true
    end
    if recorded(d, pairs, added)
        println("$(GREEN)changelog: ok$(NC)")
        return true
    end
    println("$(RED)changelog: FAILED$(NC) — `$path` changes, and the change adds no CHANGELOG entry.")
    if has_dir
        if pkg
            println(
                "    Add a fragment under changelog.d/ ending in $(join(SECTION_SUFFIXES, ", ")).",
            )
        else
            println("    Add a fragment under changelog.d/.")
        end
    else
        println("    Add a line under `## [Unreleased]` of CHANGELOG.md.")
    end
    println("    A change with nothing for a user takes the trailer `Changelog: none` in a commit message.")
    return false
end

# The stage `tense`.

const MONTH = "(?:January|February|March|April|May|June|July|August|September|October|November|December)"

"""
The words that date a text or narrate its history, each with the pattern that finds it. Only the
precise ones: `now`, `currently`, `recently`, `no longer` and `originally` describe a state as
often as a history in comments and docs (`the iterate no longer moves`, `the stage currently
active`), and `used to` alone is a participle as often (`the tolerance used to stop`).
"""
const WORDS = [
    "from now on" => r"\bfrom now on\b"i,
    "going forward" => r"\bgoing forward\b"i,
    "previously" => r"\bpreviously\b"i,
    "used to" => r"\bused to be\b|\b(?:it|this|that|which|they|there)\s+used to\b"i,
    "has been changed to" => r"\bha(?:s|ve) been changed to\b"i,
    "as of <version or date>" => Regex("\\bas of\\s+(?:v?\\d|$MONTH)", "i"),
    "since <date>" =>
        Regex("\\bsince (?:\\d{4}(?:-\\d{2}){0,2}\\b|$MONTH|\\d{1,2} $MONTH)", "i")
]

"A line that holds this text is no hit: `# tense: ignore`, or `<!-- tense: ignore -->` in Markdown."
const IGNORE = "tense: ignore"

"""
The kind of text of `path` that the stage reads: `:julia` for a `.jl` file below `src/` or `ext/`,
whose comments and triple-quoted strings it reads; `:markdown` for `README.md`, `KNOWN_ISSUES.md`,
a page below `docs/src/`, and a `CLAUDE.md` or `AGENTS.md` anywhere; `nothing` for any other file.
`CHANGELOG.md` and `changelog.d/` hold the history. A comment of `test/` names the regression that
a test guards against (`it used to raise`), so the stage does not read `test/` either.
"""
function text_kind(path)
    name = basename(path)
    (name == "CHANGELOG.md" || startswith(path, "changelog.d/")) && return nothing
    endswith(path, ".jl") && startswith(path, r"(src|ext)/") && return :julia
    endswith(path, ".md") || return nothing
    (path in ("README.md", "KNOWN_ISSUES.md") || startswith(path, "docs/src/") ||
     name in ("CLAUDE.md", "AGENTS.md")) && return :markdown
    return nothing
end

"Whether `line` opens or closes a fenced block of Markdown."
fence(line) = occursin(r"^\s*(```|~~~)", line)

"""
The prose of each line of a Julia file, or `nothing` for a line with none: a line inside a
triple-quoted string, its fenced blocks aside, or the comment of a line, the text after a `#` that
starts the line or follows a space outside a string.
"""
function julia_prose(lines)
    prose = Vector{Union{Nothing, String}}(nothing, length(lines))
    inside, fenced = false, false
    for (i, l) in enumerate(lines)
        n = count("\"\"\"", l)
        if inside || n > 0
            if fence(l)
                fenced = !fenced
            elseif !fenced
                prose[i] = l
            end
        else
            m = match(r"(?:^|\s)#(?!=)(.*)$", l)
            if m !== nothing && iseven(count(==('"'), l[1:(m.offset)]))
                prose[i] = m[1]
            end
        end
        if isodd(n)
            inside = !inside
            fenced = false
        end
    end
    return prose
end

"The prose of each line of a Markdown file, or `nothing` for a line of a fenced block."
function markdown_prose(lines)
    prose = Vector{Union{Nothing, String}}(nothing, length(lines))
    fenced = false
    for (i, l) in enumerate(lines)
        if fence(l)
            fenced = !fenced
        elseif !fenced
            prose[i] = l
        end
    end
    return prose
end

"""
`text` with its mentions blanked: code spans, quotations (`"…"` or `“…”`), an emphasis that holds
only a word of WORDS, and an emphasis that holds two or more of them, a list of the words.
"""
function mentions_blanked(text)
    t = replace(text, r"`[^`]*`" => " ", r"\"[^\"]*\"" => " ", r"“[^”]*”" => " ")
    for (_, re) in WORDS
        t = replace(t, Regex("\\*{1,2}_?(?:" * re.pattern * ")_?\\*{1,2}", "i") => " ")
    end
    list(s) = count(w -> occursin(w[2], s), WORDS) >= 2 ? " " : s
    return replace(replace(t, r"\*\*[^*]+\*\*" => list), r"(?<!\*)\*[^*]+\*(?!\*)" => list)
end

"""
The hits of the lines that `d` adds: (path, line, word, text), for each word of WORDS in the prose
of an added line (`text_kind`, `julia_prose`, `markdown_prose`), its mentions blanked. A line that
holds IGNORE is no hit. `nothing` when git fails.
"""
function tense_hits(d::Diff)
    added = added_lines(d)
    added === nothing && return nothing
    hits = Tuple{String, Int, String, String}[]
    for path in sort(collect(keys(added)))
        kind = text_kind(path)
        kind === nothing && continue
        text = show_new(d, path)
        text === nothing && continue
        lines = split(text, '\n')
        prose = kind === :julia ? julia_prose(lines) : markdown_prose(lines)
        for r in added[path], i in r

            1 <= i <= length(lines) || continue
            p = prose[i]
            (p === nothing || occursin(IGNORE, lines[i])) && continue
            p = mentions_blanked(p)
            for (w, re) in WORDS
                occursin(re, p) || continue
                push!(hits, (path, i, w, String(strip(lines[i]))))
                p = replace(p, re => " ")
            end
        end
    end
    return hits
end

"""
Stage `tense`. A line that the diff adds to a comment, a docstring, `README.md`,
`KNOWN_ISSUES.md`, a docs page or an instruction file states the present: a word of WORDS dates it
or narrates its history, which belongs in the CHANGELOG. With `blocking`, a hit fails the stage;
without, it warns. Returns whether the stage passes.
"""
function tense(d::Diff; blocking)
    hits = tense_hits(d)
    if hits === nothing
        println("$(blocking ? RED : YELLOW)tense: git cannot list the added lines$(NC)")
        return !blocking
    end
    if isempty(hits)
        println("$(GREEN)tense: ok$(NC)")
        return true
    end
    head = blocking ? "$(RED)tense: FAILED$(NC)" :
           "$(YELLOW)tense: $(length(hits)) hit(s) — advisory$(NC)"
    println(head, " — an added line dates the text or narrates its history; write the present state,")
    println("    and the history in the CHANGELOG. A line that must keep its word takes `tense: ignore`.")
    println(indent(["$p:$i: $w: $(first(l, 120))" for (p, i, w, l) in hits]))
    return !blocking
end

# The stage `format`.

"""
The `format` function of JuliaFormatter 2.14 or later, the version that the pre-commit hook
needs, or `nothing` with the reason on stdout. The harness Julia environment comes first in the
load path, as in the hook; on a CI runner, which has none, the default environment provides it.
"""
function formatter()
    env = get(ENV, "RESEARCH_HARNESS_JULIA",
        joinpath(homedir(), ".local", "share", "research-harness", "julia"))
    env in LOAD_PATH || pushfirst!(LOAD_PATH, env)
    id = Base.identify_package("JuliaFormatter")
    if id === nothing
        println("$(RED)format: FAILED$(NC) — JuliaFormatter is in no environment of the load path.")
        return nothing
    end
    package = Base.require(id)
    version = pkgversion(package)
    if version === nothing || version < v"2.14"
        println("$(RED)format: FAILED$(NC) — JuliaFormatter $version is older than 2.14.")
        return nothing
    end
    return package.format
end

"""
Stage `format`, for a range. Each `.jl` file that the range adds or changes is formatted to the
`.JuliaFormatter.toml` of the head commit, as the pre-commit hook checks the staged files. The file
and the configuration are written from the commit to a temporary directory, at their paths in the
repository, so the `ignore` patterns of the configuration apply as they do in the repository. A
file that JuliaFormatter cannot parse, or that git cannot show, is not formatted: its path and the
reason go to stderr. `showerror` runs in the latest world, so the method of JuliaFormatter's
parser, which loads at run time, prints the error. Returns whether the stage passes.
"""
function format_stage(d::Diff)
    pairs = changed(d)
    if pairs === nothing
        println("$(RED)format: FAILED$(NC) — git cannot list the changes of $(only(d.args)).")
        return false
    end
    files = [p for (s, p) in pairs if s != "D" && endswith(p, ".jl")]
    if isempty(files)
        println("$(GREEN)format: no Julia file changes$(NC)")
        return true
    end
    format = formatter()
    format === nothing && return false
    bad = mktempdir() do dir
        config = show_new(d, ".JuliaFormatter.toml")
        config === nothing || write(joinpath(dir, ".JuliaFormatter.toml"), config)
        filter(files) do path
            text = show_new(d, path)
            if text === nothing
                println(stderr, path, ": git cannot show the file of ", d.head)
                return true
            end
            file = joinpath(dir, path)
            mkpath(dirname(file))
            write(file, text)
            try
                !Base.invokelatest(format, file; overwrite = false, throw_on_error = true)
            catch e
                println(stderr, path, ": ", Base.invokelatest(sprint, showerror, e))
                true
            end
        end
    end
    if isempty(bad)
        println("$(GREEN)format: ok$(NC)")
        return true
    end
    println("$(RED)format: FAILED$(NC) — run JuliaFormatter over these files, then commit them:")
    println(indent(bad))
    return false
end

"The stages of the staged diff, for the pre-commit hook: the tense lint, as a warning."
staged_stages() = tense(staged_diff(); blocking = false)

"The stages of the range `base...head`, for CI: changelog, tense and format."
function range_stages(base, head)
    d = range_diff(base, head)
    ok = changelog(d)
    ok &= tense(d; blocking = true)
    ok &= format_stage(d)
    return ok
end

function main(args)
    if args == ["staged"]
        ok = staged_stages()
    elseif length(args) == 3 && args[1] == "range" && all(!isempty, args[2:3])
        ok = range_stages(args[2], args[3])
    else
        println(stderr, "usage: check.jl staged | check.jl range BASE HEAD")
        exit(2)
    end
    exit(ok ? 0 : 1)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
