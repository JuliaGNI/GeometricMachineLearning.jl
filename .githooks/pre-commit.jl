# The stages of the shared pre-commit hook. Canonical copy: githooks/pre-commit.jl of the
# harness. Installed beside its launcher, `pre-commit`, into each repository's .githooks/ by
# harness githooks — edit the canonical copy and re-run the installer, never the copy in a
# repository.
#
# One Julia process runs every stage except the load test, which runs in a child process:
#
#   0. test layout              BLOCKS   on a commit that touches test/, any file type
#   0.5 check.jl, staged        WARNS    the tense lint of the added lines; see `checks`
#   1. JuliaFormatter           BLOCKS   formatting is mechanical and always fixable
#   2. fatou lint               WARNS    see `lint`
#   2.5 unicode NFC             BLOCKS   the tree is NFC, so a non-NFC file is a regression
#   2.7 ast-grep                BLOCKS   a hit on a line that the commit adds; see `ast_grep`
#   3. package load             BLOCKS   catches a syntax error or a broken include
#
# Stages 1–2.7 run on STAGED .jl files only, and stage 3 runs when a .jl file is staged or its
# deletion is. The stages read the files on disk, so a staged .jl file with unstaged changes is
# refused before any stage runs. A whole-tree JuliaFormatter run is not sure to end: one has
# died inside SciML's `nest!` after 62 minutes of CPU.
#
# Included rather than run as the program file, this file defines its functions and runs nothing.

using TOML
using Unicode

const RED, YELLOW, GREEN, DIM, NC = "\e[0;31m", "\e[0;33m", "\e[0;32m", "\e[2m", "\e[0m"

"The `lines` joined, each indented by four spaces."
indent(lines) = join(("    " * l for l in lines), "\n")

"""
The paths that `git diff --cached --name-only` lists with `args`, or `nothing` when git fails.
An empty list from a git that failed would read as "nothing staged" and pass every commit, so
the caller refuses on `nothing`. Runs without `GIT_GLOB_PATHSPECS`, `GIT_LITERAL_PATHSPECS` and
`GIT_NOGLOB_PATHSPECS`, so pathspecs such as `*.jl` match files below the repository's root.
"""
function staged(args...)
    out = IOBuffer()
    cmd = addenv(`git diff --cached --name-only -z $args`,
        "GIT_GLOB_PATHSPECS" => nothing, "GIT_LITERAL_PATHSPECS" => nothing,
        "GIT_NOGLOB_PATHSPECS" => nothing)
    p = run(pipeline(ignorestatus(cmd); stdout = out))
    success(p) || return nothing
    return filter(!isempty, split(String(take!(out)), '\0'))
end

"""
The paths of `files` that have changes in the working tree that are not staged, from
`git diff --name-only`, or `nothing` when git fails. The stages read the files on disk, so such a
file would be judged on content that the commit does not hold. As in `added_lines`, the paths are
literal, no external diff program or textconv driver runs, and the diff runs without
`GIT_DIFF_OPTS`, `GIT_ICASE_PATHSPECS` and `GIT_GLOB_PATHSPECS`; `GIT_INDEX_FILE` stays, so a
`git commit <path>` compares with the index that it commits.
"""
function unstaged(files)
    isempty(files) && return String[]
    out = IOBuffer()
    cmd = addenv(
        `git --literal-pathspecs diff --name-only -z --no-ext-diff --no-textconv -- $files`,
        "GIT_DIFF_OPTS" => nothing, "GIT_ICASE_PATHSPECS" => nothing,
        "GIT_GLOB_PATHSPECS" => nothing)
    p = run(pipeline(ignorestatus(cmd); stdout = out))
    success(p) || return nothing
    return filter(!isempty, split(String(take!(out)), '\0'))
end

"The process groups that `run_boxed` runs at the moment; the exit hook of `main` kills them."
const BOXED = Set{Cint}()

"Send `signal` to the process group `group`; returns 0 when the group exists."
signal_group(group, signal) = ccall(:kill, Cint, (Cint, Cint), -group, signal)

"""
Run `cmd` in a process group of its own, with its stdout and stderr in one stream, or in two
with `apart`. After `seconds`, send the group SIGTERM, and SIGKILL 5 s later. Returns the exit
code, `128 + n` for a program that signal `n` ended, or `nothing` when the time ran out; and the
output, or with `apart` the stdout and the stderr.

The limit covers the output too: a child of `cmd` can hold a stream open after `cmd` ends.
After a time-out, the output is not read, since a process that left the group can hold a
stream for ever; the box returns once the group is gone, or 6 s after the SIGTERM, measured on
the monotonic clock. The box closes its timers before it returns. A timer whose callback is
already queued when `close` runs still runs it, so a signal can still reach the group ID after
the box returns, when the ID can belong to another group.
"""
function run_boxed(cmd, seconds; apart = false)
    out = Pipe()
    err = apart ? Pipe() : out
    p = run(
        pipeline(ignorestatus(Cmd(cmd; detach = true)); stdin = devnull, stdout = out, stderr = err);
        wait = false)
    # `detach` starts a new session, whose group ID is the PID of `p`. Read before anything
    # yields: once a program that ends at once is reaped, `getpid` throws.
    group = getpid(p)
    push!(BOXED, group)
    close(out.in)
    apart && close(err.in)
    reader = @async read(out, String)
    errors = apart ? @async(read(err, String)) : reader
    stopped = Ref{Union{Nothing, UInt64}}(nothing)
    killer = Ref{Union{Nothing, Timer}}(nothing)
    # `stopped` is set last, so the box finds the SIGKILL timer whenever it sees the stop.
    stop = Timer(seconds) do _
        killer[] = Timer(_ -> signal_group(group, Base.SIGKILL), 5)
        signal_group(group, Base.SIGTERM)
        stopped[] = time_ns()
    end
    wait(p)
    while stopped[] === nothing && !(istaskdone(reader) && istaskdone(errors))
        sleep(0.05)
    end
    close(stop)
    if stopped[] !== nothing
        while signal_group(group, 0) == 0 && time_ns() - stopped[] < 6_000_000_000
            sleep(0.1)
        end
        close(killer[])
        delete!(BOXED, group)
        return apart ? (nothing, "", "") : (nothing, "")
    end
    delete!(BOXED, group)
    code = p.termsignal == 0 ? p.exitcode : 128 + p.termsignal
    return apart ? (code, fetch(reader), fetch(errors)) : (code, fetch(reader))
end

"""
Stage 0. A commit that touches test/ — any file, a deletion too — must leave the tests in the
layout of the test convention. `test-layout.jl` is installed beside this program by harness
githooks; a missing copy blocks rather than skips, because a stage that skips itself reports
"clean" when it checked nothing. It checks the working tree, not the index: a staged `.jl` file
with unstaged changes is refused before any stage runs (see `unstaged`), and every other file
that it reads, staged or not, is checked as it is on disk.

The script goes into a module of its own and its `violations` runs here: its command-line block
calls `exit`, and runs only when the script is the program file.
"""
function test_layout(root)
    script = joinpath(root, ".githooks", "test-layout.jl")
    if !isfile(script)
        println("$(RED)test layout: .githooks/test-layout.jl is missing$(NC) — re-run harness githooks --apply.")
        return false
    end
    found = try
        layout = Module(:TestLayout)
        Base.include(layout, script)
        @invokelatest layout.violations(root)
    catch e
        [sprint(showerror, e)]
    end
    if isempty(found)
        println("$(GREEN)test layout: ok$(NC)")
        return true
    end
    println("$(RED)test layout: FAILED$(NC) — the tests are not in the layout of the convention:")
    println(indent(split(join(found, "\n"), '\n')))
    return false
end

"""
Stage 0.5: the stages of `.githooks/check.jl` on the staged diff, which only warn: the tense lint
of the added lines. The `static` job of CI runs the same file on the diff of a pull request, where
its stages block. A missing `check.jl`, or one that throws, is a warning, not a refusal, because
nothing that it checks here blocks a commit.

The script goes into a module of its own, as `test_layout` does, so its constants and functions
do not meet the ones of this file.
"""
function checks(root)
    script = joinpath(root, ".githooks", "check.jl")
    if !isfile(script)
        println("$(YELLOW)checks: .githooks/check.jl is missing$(NC) — re-run harness githooks --apply.")
        return true
    end
    try
        static = Module(:Checks)
        Base.include(static, script)
        return @invokelatest static.staged_stages()
    catch e
        println("$(YELLOW)checks: .githooks/check.jl failed$(NC) — ", sprint(showerror, e))
        return true
    end
end

"""
The first two lines of the error `e`, joined with ` — `: its message and, for a parse error of
TOML or of JuliaFormatter, the line that gives the location. A `ParseError` of Julia, Base's or
the one that JuliaFormatter's parser throws, prints its reason after ` ── ` on a line below
those two, behind the marker of the span, such as `#└────┘`, which holds no space; the text
after the first ` ── ` of the last such line follows. `showerror` runs in the latest world, so
the method of a package that the hook loads at run time, such as JuliaFormatter's parser, prints
the error.
"""
function headline(e)
    lines = split(Base.invokelatest(sprint, showerror, e), '\n')
    parts = first(lines, 2)
    nameof(typeof(e)) === :ParseError || return join(parts, " — ")
    marked = findlast(l -> occursin(" ── ", l), lines[3:end])
    marked === nothing ||
        push!(parts, strip(last(split(lines[2 + marked], " ── "; limit = 2))))
    return join(parts, " — ")
end

"""
Whether JuliaFormatter's `format` finds the file `f` formatted. A throw counts as not formatted,
with `f` and the `headline` of the error on stderr.
"""
function formatted(format, f)
    try
        return Base.invokelatest(format, f; overwrite = false, throw_on_error = true)
    catch e
        println(stderr, f, ": ", headline(e))
        return false
    end
end

"The harness Julia environment, which holds the packages that the stages load."
function harness_environment()
    get(ENV, "RESEARCH_HARNESS_JULIA",
        joinpath(homedir(), ".local", "share", "research-harness", "julia"))
end

"""
Stage 1. Honours this repository's own .JuliaFormatter.toml. A hook cannot reach an MCP
server, so this calls JuliaFormatter directly, from the harness Julia environment.

Checked one file at a time: `format(files)` returns a single Bool for the whole batch, so its
message could only name every staged file. Per file costs nothing: the batch call formats each
file on its own anyway, and `.JuliaFormatter.toml` is found by searching upward from the file
either way. A file whose `format` throws, such as one that does not parse, is not formatted: its
name and the error's message and location go to stderr, and the other files are still checked. A
JuliaFormatter that does not load, or is older than 2.14, marks every file.
"""
function formatting(files)
    format = try
        env = harness_environment()
        pushfirst!(LOAD_PATH, env)
        id = Base.identify_package("JuliaFormatter")
        id === nothing &&
            error("JuliaFormatter is in no environment of the load path; $env is first")
        formatter = Base.require(id)
        version = pkgversion(formatter)
        version !== nothing && version >= v"2.14" ||
            error("JuliaFormatter $version is older than 2.14, which the hook needs; $env pins it")
        formatter.format
    catch e
        println(stderr, sprint(showerror, e))
        nothing
    end
    bad = format === nothing ? files : filter(f -> !formatted(format, f), files)
    if isempty(bad)
        println("$(GREEN)formatting: ok$(NC)")
        return true
    end
    println(stderr, "not formatted:\n", join(bad, "\n"))
    println("$(RED)formatting: FAILED$(NC) — run JuliaFormatter over the files above, then re-stage.")
    return false
end

"""
Stage 2, advisory. `fatou lint` never blocks, because it produces findings that are wrong.
`unused-import` does not follow `include`, so it flags load-bearing imports in every module
file; `docstring-argument-mismatch` cannot see that `f(::Type{T}, s)` binds `T`. Both can be
silenced one at a time: `# fatou-ignore <rule>` on its own line, directly above the finding,
silences it. A trailing comment on the same line does nothing, and `fatou.toml` rejects
`per-file-ignores`.

fatou writes its findings and its summary to stderr, not stdout, and exits 1 when it has any,
so the verdict comes from the exit status and both streams are read. The exit status does not
tell a finding from an error: fatou exits 1 for a path it cannot walk too, and 2 for an unknown
option. So a finding is a line of the form `<path>:<line>:<col>: …`, which `--output concise`
prints, and a non-zero exit with no such line is a failure of fatou, which skips the stage. The
paths follow `--`, so a staged path that starts with `-` is no option.

Time-boxed: `fatou lint` does not always end. On a generated source file of 25 MB and 91 625
lines, two runs each burned a core for six and a half hours. An advisory stage that hangs is
worse than one that fails, because a hung commit looks like nothing happening rather than like
a refusal. 60 s is about 600 times the measured whole-tree time of a large package.
"""
function lint(files)
    if Sys.which("fatou") === nothing
        println("$(YELLOW)fatou lint: skipped — fatou is not on the PATH$(NC)")
        return
    end
    # A fatou on the PATH that the system cannot start, such as a script whose interpreter is
    # missing, makes the start throw; the stage is advisory, so it is skipped.
    code, out = try
        run_boxed(`fatou lint --force-exclude --output concise -- $files`, 60)
    catch e
        e isa Base.IOError || rethrow()
        println("$(YELLOW)fatou lint: could not start — stage skipped, not a failure$(NC)")
        println(indent(split(sprint(showerror, e), '\n')))
        return
    end
    if code === nothing
        println("$(YELLOW)fatou lint: timed out after 60s — stage skipped, not a failure$(NC)")
        println("    A staged file is pathological for fatou.")
    elseif code == 0
        println("$(GREEN)fatou lint: clean$(NC)")
    else
        lines = filter(!isempty, split(out, '\n'))
        findings = count(l -> occursin(r"^.+:\d+:\d+: ", l), lines)
        if findings == 0
            println("$(YELLOW)fatou lint: fatou failed with exit status $code — stage skipped, not a failure$(NC)")
        else
            println("$(YELLOW)fatou lint: $findings finding(s) — advisory, not blocking$(NC)")
        end
        isempty(lines) || println(indent(lines))
    end
end

"""
Stage 2.5. Sources here are NFC-normalised: `ū`, `ḡ`, `ṗ`, `ẋ` as a single codepoint rather
than a base letter plus a combining mark. Julia's parser normalises identifiers to NFC, so an
NFD file compiles to byte-identical symbols and nothing about dispatch changes — but every
byte-matching tool (grep, ripgrep, an editor search, an agent's string replacement,
Documenter's doctest comparison) then fails to match a pattern typed in NFC, silently.

Blocking, because the invariant holds tree-wide: every tracked file in Packages/ and
Experiments/ is NFC, so anything this stage reports is a regression rather than a backlog.

The invariant is `s == Unicode.normalize(s, :NFC)`, never the absence of combining marks:
`q̇`, `v̄` and `f̄` have no precomposed codepoint and stay two codepoints under NFC.

The check is here rather than a call of ~/Research/Harness/githooks/nfc.jl, as the other stages
are: a hook that skips itself because a path outside the repository is missing reports "clean"
when it checked nothing. `nfc.jl --apply` fixes what this reports.
"""
function nfc(files)
    bad = filter(files) do f
        s = read(f, String)
        isvalid(s) && s != Unicode.normalize(s, :NFC)
    end
    if isempty(bad)
        println("$(GREEN)unicode: NFC$(NC)")
        return true
    end
    println("$(RED)unicode: $(length(bad)) file(s) not NFC$(NC)")
    println(indent(bad))
    println("    $(DIM)fix: julia --startup-file=no ~/Research/Harness/githooks/nfc.jl --apply <files>$(NC)")
    return false
end

"""
The package `name` of the harness environment, loaded. Throws when no environment of the load
path holds it.
"""
function harness_package(name)
    env = harness_environment()
    env in LOAD_PATH || pushfirst!(LOAD_PATH, env)
    id = Base.identify_package(name)
    id === nothing && error("$name is in no environment of the load path, which holds $env")
    return Base.require(id)
end

"The path before the rename of each staged file that the commit renames, by its new path."
function renamed()
    out = read(`git diff --cached --name-status -z -M --diff-filter=R`, String)
    fields = split(out, '\0'; keepempty = false)
    return Dict(fields[i + 2] => fields[i + 1] for i in 1:3:length(fields))
end

"""
The commits that the merge in progress merges into HEAD, from the file `MERGE_HEAD` of the
repository; more than one for an octopus merge, and none outside a merge.
"""
function merge_heads()
    success(`git rev-parse -q --verify MERGE_HEAD`) || return String[]
    return split(read(readchomp(`git rev-parse --git-path MERGE_HEAD`), String))
end

const GIT_UNESCAPES = Dict{UInt8, UInt8}(
    UInt8('a') => 0x07,
    UInt8('b') => 0x08,
    UInt8('t') => 0x09,
    UInt8('n') => 0x0a,
    UInt8('v') => 0x0b,
    UInt8('f') => 0x0c,
    UInt8('r') => 0x0d,
    UInt8('"') => UInt8('"'),
    UInt8('\\') => UInt8('\\')
)

"Decode a C-quoted git path literal (including its surrounding quotes), or return `nothing` if malformed."
function unquote_git_path(s)
    ncodeunits(s) >= 2 && first(s) == '"' && last(s) == '"' || return nothing
    raw = codeunits(s)
    last_inner = length(raw) - 1
    out = UInt8[]
    sizehint!(out, last_inner - 1)
    i = 2
    while i <= last_inner
        b = raw[i]
        if b != UInt8('\\')
            push!(out, b)
            i += 1
            continue
        end
        i += 1
        i <= last_inner || return nothing
        e = raw[i]
        mapped = get(GIT_UNESCAPES, e, nothing)
        if mapped !== nothing
            push!(out, mapped)
            i += 1
        elseif UInt8('0') <= e <= UInt8('3') && i + 2 <= last_inner &&
               UInt8('0') <= raw[i + 1] <= UInt8('7') &&
               UInt8('0') <= raw[i + 2] <= UInt8('7')
            val = ((e - UInt8('0')) << 6) | ((raw[i + 1] - UInt8('0')) << 3) |
                  (raw[i + 2] - UInt8('0'))
            push!(out, UInt8(val))
            i += 3
        else
            return nothing
        end
    end
    return String(out)
end

"""
The lines, counted from 1, that the commit adds to the staged file `file`, whose path before a
rename is `old` (`nothing` for a file that the commit does not rename): one range per hunk, from
the `+c,d` side of each hunk header of `git diff --cached -U0`. A header with no `,d` adds one
line, and one with `,0` adds none.

In a merge, a line is added only when it is new against every parent: the ranges are the
intersection of those against HEAD and those against each commit of `merge_heads`, which
`git diff --cached <commit>` gives. A line that a parent other than HEAD brings in unchanged is
thus no added line.

Rename detection pairs two paths only when both are in the pathspec, so `old` goes in beside
`file`, and a pure rename adds no line. `-M` asks for the detection whatever `diff.renames`
says. The diff pins `core.quotePath=false`, `diff.noprefix=false`, `diff.mnemonicPrefix=false`,
`--src-prefix=a/`, and `--dst-prefix=b/` so `+++` headers carry a fixed `b/` prefix, decodes
C-quoted `+++ "b/..."` headers for paths with quotes, backslashes or control characters, and
collects `@@` hunks only for `file`, ignoring `+++` lines inside hunk bodies. The other options
keep the repository's configuration from changing the hunks: an external diff program, a textconv
driver, a `-diff` attribute and `diff.interHunkContext`. The paths are literal, so a name such as
`a[b].jl` matches no other file. The diff runs without `GIT_DIFF_OPTS`, which sets the context of
each hunk, and without `GIT_ICASE_PATHSPECS` and `GIT_GLOB_PATHSPECS`, with which git refuses
literal paths; every other variable, such as `GIT_DIR` and `GIT_INDEX_FILE`, stays.
"""
function added_lines(file, old)
    paths = old === nothing ? [file] : [file, old]
    options = `--no-color --no-ext-diff --no-textconv --text --inter-hunk-context=0 -M`
    # No commit diffs against HEAD, and against the empty tree before the first commit.
    function against(commit...)
        cmd = `git -c core.quotePath=false -c diff.noprefix=false -c diff.mnemonicPrefix=false --literal-pathspecs diff --cached $commit -U0 --src-prefix=a/ --dst-prefix=b/ $options -- $paths`
        diff = read(
            addenv(cmd, "GIT_DIFF_OPTS" => nothing, "GIT_ICASE_PATHSPECS" => nothing,
                "GIT_GLOB_PATHSPECS" => nothing),
            String)
        out = UnitRange{Int}[]
        in_header = false
        match_file = false
        for line in eachline(IOBuffer(diff))
            if startswith(line, "diff --git ")
                in_header = true
                match_file = false
            elseif in_header && startswith(line, "+++ b/")
                target = line[7:end]
                # git appends a trailing tab to `+++ b/<path>` when `<path>` contains a space.
                match_file = target == file ||
                             (occursin(' ', file) && target == file * "\t")
            elseif in_header && startswith(line, "+++ \"")
                # git also appends a trailing tab after the closing quote when the path has a space.
                quoted = endswith(line, "\"\t") ? chop(SubString(line, 5); tail = 1) :
                         SubString(line, 5)
                decoded = unquote_git_path(quoted)
                match_file = decoded !== nothing && decoded == "b/" * file
            elseif startswith(line, "@@ ")
                in_header = false
                match_file || continue
                m = match(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", line)
                m === nothing && continue
                c = parse(Int, m[1])
                push!(out, c:(c + (m[2] === nothing ? 1 : parse(Int, m[2])) - 1))
            end
        end
        return out
    end
    ranges = against()
    for commit in merge_heads()
        theirs = against(commit)
        ranges = filter(!isempty, [intersect(r, t) for r in ranges for t in theirs])
    end
    return ranges
end

"""
The hit that the line `line` of `ast-grep scan --json=stream` describes, with its lines counted
from 1, or `nothing` for a line that is no JSON object with the fields of a hit. `JSON` is the
package, loaded at run time, so the caller calls this in the latest world.
"""
function hit(JSON, line)
    try
        o = JSON.parse(line)
        range = o["range"]
        return (file = o["file"]::String, first = range["start"]["line"]::Int + 1,
            last = range["end"]["line"]::Int + 1, rule = o["ruleId"]::String,
            severity = o["severity"]::String, message = o["message"]::String)
    catch e
        # A line that does not parse, a value that is no object, a missing key or a wrong type.
        e isa Union{ArgumentError, MethodError, KeyError, TypeError} || rethrow()
        return nothing
    end
end

"Whether the resolved path `path` lies strictly outside the resolved checkout `real_root`."
outside_checkout(path, real_root) = first(splitpath(relpath(path, real_root))) == ".."

"""
The first `sgconfig.yml` in a directory strictly above `real_root`, or `nothing` when none exists.
Never inspects `real_root` itself, so a configuration inside the scanned checkout cannot enable
native parser loading or shadow a parent configuration.
"""
function parent_ast_grep_config(real_root)
    dir = dirname(real_root)
    dir == real_root && return nothing
    while true
        candidate = joinpath(dir, "sgconfig.yml")
        isfile(candidate) && return candidate
        parent = dirname(dir)
        parent == dir && return nothing
        dir = parent
    end
end

"""
Build the shared scan command, or return the reason why it cannot run. When
`RESEARCH_HARNESS_AST_GREP_CONFIG` is set, that file is used; otherwise the first `sgconfig.yml`
in a directory strictly above `root` is used. In both cases the resolved configuration path must
lie outside `realpath(root)`, so a file inside the scanned checkout cannot load a native parser.
"""
function ast_grep_command(root, files)
    exe = Sys.which("ast-grep")
    exe === nothing && return "ast-grep is not on the PATH"
    real_root = realpath(root)
    config = get(ENV, "RESEARCH_HARNESS_AST_GREP_CONFIG", "")
    if !isempty(config)
        isabspath(config) ||
            return "RESEARCH_HARNESS_AST_GREP_CONFIG must be an absolute path"
        isfile(config) || return "trusted ast-grep config is not a file"
    else
        config = parent_ast_grep_config(real_root)
        config === nothing && return "no sgconfig.yml in a directory above the checkout"
    end
    config = realpath(config)
    outside_checkout(config, real_root) ||
        return "trusted ast-grep config must be outside the checkout"
    cmd = `$(abspath(exe)) scan --config $config --custom-languages allow --inspect entity --json=stream -- $files`
    return Cmd(cmd; dir = root)
end

"""
Stage 2.7. `ast-grep scan` runs, once over the staged files, the rules of the trusted configuration
selected by `RESEARCH_HARNESS_AST_GREP_CONFIG` or the nearest `sgconfig.yml` strictly above the
checkout. A hit of severity `error` blocks when the commit
adds a line of its range, and is advisory otherwise, so hits that a file already holds do not block
an unrelated commit. In a merge, a line that the commit adds is one that is new against every
parent (see `added_lines`), so a merge does not block on the hits that the merged branch holds.
A hit of severity `warning` or `hint` never blocks: it is printed as
advisory, after the hits of severity `error`. A hit of severity `info`, such as one of the rule
`parse-error`, is not printed. `ast-grep: clean` means no hit of severity `error`, `warning` or
`hint`. `# ast-grep-ignore: <rule-id>` at the end of the hit's line or on the line above
silences a hit: ast-grep drops it.

Julia is a custom language of ast-grep, whose parser is a native library, and ast-grep loads it
only with `--custom-languages allow`. With `--inspect entity`, ast-grep prints on stderr the
number of rules that it applies to each file; with `--json=stream`, stdout holds one JSON object
per hit, which JSON of the harness environment reads.

ast-grep and its parser are installed on each machine, so a run that gives no verdict skips the
stage with one line and passes, as stage 2 does for fatou: no ast-grep on the PATH, one that
cannot start, no trusted config, a run that the time box ends, an exit code other than 0 and 1,
a run that applies no rule to any staged file, an output that is not one JSON object per line,
and a JSON that does not load. The time box is that of stage 2.

The scan reads the working tree, and the added lines come from the index. The two hold the same
text, because a staged `.jl` file with unstaged changes is refused before any stage runs (see
`unstaged`).
"""
function ast_grep(files; seconds = 60)
    skip(why) = (println("$(YELLOW)ast-grep: skipped — $why$(NC)"); true)
    cmd = ast_grep_command(pwd(), files)
    cmd isa String && return skip(cmd)
    code, out, err = try
        run_boxed(cmd, seconds; apart = true)
    catch e
        e isa Base.IOError || rethrow()
        return skip("ast-grep could not start")
    end
    code === nothing && return skip("ast-grep timed out after $(seconds)s")
    if code ∉ (0, 1)
        said = filter(l -> !isempty(l) && !startswith(l, "sg: "), strip.(split(err, '\n')))
        return skip("ast-grep exited with status $code" *
                    (isempty(said) ? "" : ": " * first(said)))
    end
    any(m -> parse(Int, m[1]) > 0, eachmatch(r"appliedRuleCount=(\d+)", err)) ||
        return skip("ast-grep applied no rule to the staged files")
    lines = filter(!isempty, split(out, '\n'))
    if isempty(lines)
        println("$(GREEN)ast-grep: clean$(NC)")
        return true
    end
    JSON = try
        harness_package("JSON")
    catch e
        e isa InterruptException && rethrow()
        return skip("JSON does not load: " * first(split(sprint(showerror, e), '\n')))
    end
    hits = [Base.invokelatest(hit, JSON, l) for l in lines]
    any(isnothing, hits) && return skip("its output is not one JSON object per line")
    found = filter(h -> h.severity == "error", hits)
    others = filter(h -> h.severity in ("warning", "hint"), hits)
    olds = renamed()
    added = Dict{String, Vector{UnitRange{Int}}}()
    function adds(h)
        ranges = get!(() -> added_lines(h.file, get(olds, h.file, nothing)), added, h.file)
        return any(r -> !isempty(intersect(r, h.first:h.last)), ranges)
    end
    blocking = filter(adds, found)
    advisory = filter(!adds, found)
    report(hs) = indent(["$(h.file):$(h.first): $(h.rule): $(h.message)" for h in hs])
    if !isempty(blocking)
        println("$(RED)ast-grep: FAILED$(NC) — fix each hit below, or silence it with `# ast-grep-ignore: <rule-id>`:")
        println(report(blocking))
    end
    if !isempty(advisory)
        println("$(YELLOW)ast-grep: $(length(advisory)) hit(s) on lines this commit does not add — advisory$(NC)")
        println(report(advisory))
    end
    if !isempty(others)
        println("$(YELLOW)ast-grep: $(length(others)) hit(s) of severity warning or hint — advisory$(NC)")
        println(report(others))
    end
    isempty(found) && isempty(others) && println("$(GREEN)ast-grep: clean$(NC)")
    return isempty(blocking)
end

"""
The `name` of `Project.toml` in the current directory, of any type, when the file has both a
`name` and a `uuid`; `nothing` when it has no file, no `name` or no `uuid`, which is no package.
For a `name` with no `uuid`, it prints the line that says no load test runs, since a `name`
reads as a package. Throws `TOML.ParserError` for a `Project.toml` that does not parse.
"""
function package_name()
    isfile("Project.toml") || return nothing
    project = TOML.parsefile("Project.toml")
    haskey(project, "name") || return nothing
    if !haskey(project, "uuid")
        println("$(YELLOW)loads: skipped$(NC) — Project.toml has a `name` and no `uuid`, so no load test runs.")
        return nothing
    end
    return project["name"]
end

"""
Whether the package name `name` is a Julia identifier that the parser reads as exactly that name.
The load test puts the name into Julia source, so any other name could run code of its own.
`Base.isidentifier` accepts a keyword such as `end`; the parser of the running Julia refuses it.
"""
function identifier(name)
    name isa AbstractString && Base.isidentifier(name) &&
        Meta.parse(name; raise = false) === Symbol(name)
end

"""
Stage 3, only for an actual package, whose Project.toml has a name and a uuid: an experiment
repository has a Project.toml without a name.

The package loads in a child process started with `Base.julia_cmd()`, the binary of this
process, in the repository's own environment: JuliaFormatter and most packages share
PrecompileTools and Preferences, and in one process the one loaded second gets the first one's
versions.

The output is captured from the one run and filtered rather than tailed: for the failure this
stage exists to catch, the cause — `ERROR: LoadError` and the file:line — is at the top, and a
tail keeps backtrace frames and the "Failed to precompile" summary while it drops the cause.
Dropping the ` [n] frame` and `  @ Module` lines leaves the message and its location in the
first lines. The report starts at the first line that holds `ERROR:`, else at the first line,
and shows at most 20 lines: a package that prints while it loads would push the cause past them.

The child runs in `run_boxed`, so a load that does not end within `seconds` is a refusal.
"""
function load(pkg; seconds = 600)
    cmd = `$(Base.julia_cmd()) --startup-file=no --project=. -e "using $pkg"`
    code, out = run_boxed(cmd, seconds)
    if code == 0
        println("$(GREEN)loads: ok$(NC)")
        return true
    end
    if code === nothing
        println("$(RED)loads: FAILED$(NC) — `using $pkg` timed out after $(seconds)s.")
        return false
    end
    println("$(RED)loads: FAILED$(NC) — `using $pkg` errors:")
    lines = filter(l -> !occursin(r"^\s*\[\d+\]\s|^\s*@ ", l), split(out, '\n'))
    start = something(findfirst(l -> occursin("ERROR:", l), lines), 1)
    println(indent(first(lines[start:end], 20)))
    return false
end

function refuse_unlisted()
    println("\n$(RED)pre-commit: could not list staged files.$(NC) Refusing to pass silently.\n")
    exit(1)
end

function main()
    root = try
        readchomp(`git rev-parse --show-toplevel`)
    catch
        exit(1)
    end
    cd(root)
    # An interrupt ends this process at once; the boxed children run in groups of their own,
    # which the interrupt does not reach, so they are killed on the way out.
    atexit(() -> foreach(group -> signal_group(group, Base.SIGKILL), BOXED))

    jl = staged("--diff-filter=ACMRT", "--", "*.jl")
    jl === nothing && refuse_unlisted()
    deleted = staged("--diff-filter=D", "--", "*.jl")
    deleted === nothing && refuse_unlisted()
    tests = staged("--", "test/")
    tests === nothing && refuse_unlisted()

    # Every stage reads each staged path as a file; a symlink to a missing file or to a
    # directory would make the first stage that reads it throw.
    notfiles = filter(!isfile, jl)
    if !isempty(notfiles)
        for f in notfiles
            println("$(RED)pre-commit: $f is not a file$(NC) — stage a file in its place.")
        end
        println("\n$(RED)pre-commit failed.$(NC) Use --no-verify only if you know why.\n")
        exit(1)
    end

    # Every stage reads the files on disk, so a staged .jl file with unstaged changes would be
    # judged on content that the commit does not hold; it is refused before any stage runs.
    partly = unstaged(jl)
    if partly === nothing
        println("\n$(RED)pre-commit: could not list unstaged changes.$(NC) Refusing to pass silently.\n")
        exit(1)
    end
    if !isempty(partly)
        for f in partly
            println("$(RED)pre-commit: $f has changes that are not staged$(NC)")
        end
        println("    The stages check the files on disk, not the staged content. Stage the rest of")
        println("    each file above, or move its unstaged edits aside, then commit again.")
        println("\n$(RED)pre-commit failed.$(NC) Use --no-verify only if you know why.\n")
        exit(1)
    end

    ok = isempty(tests) || test_layout(root)
    ok &= checks(root)
    if isempty(jl) && isempty(deleted)
        ok ||
            println("\n$(RED)pre-commit failed.$(NC) Use --no-verify only if you know why.\n")
        exit(ok ? 0 : 1)
    end

    println("\n$(DIM)pre-commit$(NC)  $(length(jl)) staged .jl file(s), $(length(deleted)) deleted")
    # A deletion has no file to check; it can still break an `include`, so it runs the load test.
    if !isempty(jl)
        ok &= formatting(jl)
        lint(jl)
        ok &= nfc(jl)
        ok &= ast_grep(jl)
    end
    pkg = try
        package_name()
    catch e
        e isa TOML.ParserError || rethrow()
        println("$(RED)Project.toml: does not parse$(NC) — ", headline(e))
        ok = false
        nothing
    end
    if pkg !== nothing && !identifier(pkg)
        println("$(RED)Project.toml: the name $(repr(pkg)) is not a Julia identifier$(NC) — no load test runs.")
        ok = false
        pkg = nothing
    end
    pkg === nothing || (ok &= load(pkg))

    if !ok
        println("\n$(RED)pre-commit failed.$(NC) Use --no-verify only if you know why.\n")
        exit(1)
    end
    println()
    exit(0)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
