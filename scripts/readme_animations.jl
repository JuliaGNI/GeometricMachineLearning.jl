#!/usr/bin/env julia
# Generate dark- and light-mode README animations for GeometricMachineLearning.jl:
# GSympNet (symplectic by construction) versus an unconstrained MLP map on
# long-time nonlinear pendulum phase-space rollouts.
#
# Usage:
#   julia --project=scripts scripts/readme_animations.jl --results-dir results
#   julia --project=scripts scripts/readme_animations.jl --results-dir results --keyframes-only

using CairoMakie
using GeometricMachineLearning
using Random

include(joinpath(@__DIR__, "utilities", "pendulum.jl"))

function find_img2webp()
    exe = Sys.which("img2webp")
    exe !== nothing && return exe
    fallback = "/opt/homebrew/bin/img2webp"
    isfile(fallback) && return fallback
    error(
        "`img2webp` was not found on PATH. Install `webp`, or pass `--keyframes-only` for static PNGs."
    )
end

struct ThemeSpec
    name::String
    bg::String
    panel::String
    border::String
    grid::String
    text::String
    subtext::String
    geo::String
    std::String
    ref::String
end

const DARK_THEME = ThemeSpec(
    "dark",
    "#0D1117",
    "#131922",
    "#2A3546",
    "#1E293B",
    "#E6EDF3",
    "#94A2B6",
    "#38BDF8",
    "#FB923C",
    "#E6EDF3"
)

const LIGHT_THEME = ThemeSpec(
    "light",
    "#FFFFFF",
    "#F8FAFC",
    "#D8E0E9",
    "#E5EBF2",
    "#0F172A",
    "#54647B",
    "#0284C7",
    "#EA580C",
    "#334155"
)

function parse_args(args)
    results_dir = nothing
    keyframes_only = false
    i = 1
    while i <= length(args)
        if args[i] == "--results-dir"
            i < length(args) || error("Missing value after --results-dir.")
            results_dir = String(args[i + 1])
            i += 2
        elseif startswith(args[i], "--results-dir=")
            results_dir = String(split(args[i], "="; limit = 2)[2])
            i += 1
        elseif args[i] == "--keyframes-only"
            keyframes_only = true
            i += 1
        else
            error("Unknown argument: $(args[i])")
        end
    end
    (results_dir === nothing || isempty(strip(results_dir))) &&
        error("Pass --results-dir <dir> to specify a non-empty output directory.")
    return (; results_dir, keyframes_only)
end

function style_axis!(ax, th::ThemeSpec)
    ax.backgroundcolor = th.panel
    ax.xgridcolor = th.grid
    ax.ygridcolor = th.grid
    ax.xgridwidth = 0.8
    ax.ygridwidth = 0.8
    ax.topspinecolor = th.border
    ax.bottomspinecolor = th.border
    ax.leftspinecolor = th.border
    ax.rightspinecolor = th.border
    ax.topspinevisible = true
    ax.rightspinevisible = true
    ax.xtickcolor = th.border
    ax.ytickcolor = th.border
    ax.xticklabelcolor = th.subtext
    ax.yticklabelcolor = th.subtext
    ax.xlabelcolor = th.text
    ax.ylabelcolor = th.text
    ax.titlecolor = th.text
    ax.titlesize = 13.5
    ax.xlabelsize = 12
    ax.ylabelsize = 12
    ax.xticklabelsize = 10.5
    ax.yticklabelsize = 10.5
    return ax
end

function build_header!(
        fig, th::ThemeSpec, title_str, subtitle_str, leg_entries, labels, counter_obs)
    header = fig[1, 1:2] = GridLayout()

    left = header[1, 1] = GridLayout()
    Label(
        left[1, 1], title_str;
        color = th.text, fontsize = 18.5, font = :bold, halign = :left, tellwidth = false
    )
    Label(
        left[2, 1], subtitle_str;
        color = th.subtext, fontsize = 11.5, halign = :left, tellwidth = false
    )
    rowgap!(left, 2)

    right = header[1, 2] = GridLayout()
    Legend(
        right[1, 1], leg_entries, labels;
        orientation = :horizontal, framevisible = false,
        labelcolor = th.text, labelsize = 11.5,
        patchsize = (20, 10), colgap = 12, halign = :right, tellwidth = false
    )
    Label(
        right[2, 1], counter_obs;
        color = th.subtext, fontsize = 11.5, halign = :right, tellwidth = false
    )
    rowgap!(right, 2)
    colsize!(header, 1, Relative(0.56))
    colsize!(header, 2, Relative(0.44))
    return header
end

function encode_webp(frames::Vector{String}, outpath::String, fps::Int, img2webp::String)
    ms = round(Int, 1000 / fps)
    cmd_args = String["-loop", "0"]
    for (idx, f) in enumerate(frames)
        d = idx == length(frames) ? 1200 : ms
        push!(cmd_args, "-d", string(d), "-mixed", "-q", "82", "-m", "4", f)
    end
    push!(cmd_args, "-o", outpath)
    run(`$img2webp $cmd_args`)
    return outpath
end

# Unconstrained residual MLP baseline trained on the exact same next-step pairs
function train_baseline_map(X, Y; epochs = 500, lr = 8e-3, seed = 2026)
    rng = Xoshiro(seed)
    h = 16
    p = (
        W1 = sqrt(2.0 / 2) * randn(rng, h, 2), b1 = zeros(h),
        W2 = sqrt(2.0 / h) * randn(rng, h, h), b2 = zeros(h),
        W3 = 0.05 * randn(rng, 2, h), b3 = zeros(2)
    )
    m = map(zero, p)
    v = map(zero, p)
    β1, β2, ϵ = 0.9, 0.999, 1e-8
    N = size(X, 2)
    losses = Float64[]
    for ep in 1:epochs
        Z1 = p.W1 * X .+ p.b1
        A1 = tanh.(Z1)
        Z2 = p.W2 * A1 .+ p.b2
        A2 = tanh.(Z2)
        Yhat = X .+ (p.W3 * A2 .+ p.b3)
        E = Yhat .- Y
        push!(losses, sum(abs2, E) / N)

        dY = (2.0 / N) .* E
        gW3 = dY * A2'
        gb3 = vec(sum(dY; dims = 2))
        dA2 = p.W3' * dY
        dZ2 = dA2 .* (1.0 .- A2 .^ 2)
        gW2 = dZ2 * A1'
        gb2 = vec(sum(dZ2; dims = 2))
        dA1 = p.W2' * dZ2
        dZ1 = dA1 .* (1.0 .- A1 .^ 2)
        gW1 = dZ1 * X'
        gb1 = vec(sum(dZ1; dims = 2))

        gs = (W1 = gW1, b1 = gb1, W2 = gW2, b2 = gb2, W3 = gW3, b3 = gb3)
        for k in keys(p)
            mk = m[k]
            vk = v[k]
            pk = p[k]
            gk = gs[k]
            @. mk = β1 * mk + (1 - β1) * gk
            @. vk = β2 * vk + (1 - β2) * gk^2
            m̂ = mk ./ (1 - β1^ep)
            v̂ = vk ./ (1 - β2^ep)
            @. pk -= lr * m̂ / (sqrt(v̂) + ϵ)
        end
    end
    step_fn(z) = z .+
                 vec(p.W3 * tanh.(p.W2 * tanh.(p.W1 * reshape(z, 2, 1) .+ p.b1) .+ p.b2) .+
                     p.b3)
    return step_fn, losses
end

function compute_sympnet_data()
    Random.seed!(2026)
    Δt = 0.1
    # Training trajectory on the pendulum (short noisy segment: 140 steps)
    qp_data = pendulum_data((q = [0.0], p = [1.35]); timespan = (0.0, 14.0), timestep = Δt)
    rng = Xoshiro(2026)
    qp_noisy = (
        q = qp_data.q .+ 0.035 .* randn(rng, size(qp_data.q)),
        p = qp_data.p .+ 0.035 .* randn(rng, size(qp_data.p))
    )

    dl = DataLoader(qp_noisy; suppress_info = true)
    gsympnet = GSympNet(dl; upscaling_dimension = 8, n_layers = 4)
    g_nn = NeuralNetwork(gsympnet, CPU(), Float64)
    g_opt = TrainingOptimizer(g_nn.params; algorithm = Adam(), linesearch = 3e-3)

    nepochs = 500
    g_loss = train!(g_nn, g_opt, dl, Batch(24), nepochs; show_progress = false)

    # Train unconstrained residual MLP on exact same one-step pairs
    X_in = vcat(qp_noisy.q[:, 1:(end - 1)], qp_noisy.p[:, 1:(end - 1)])
    Y_out = vcat(qp_noisy.q[:, 2:end], qp_noisy.p[:, 2:end])
    mlp_step, mlp_loss = train_baseline_map(
        X_in, Y_out; epochs = nepochs, lr = 8e-3, seed = 2026)

    # Long-time rollout (600 steps = 60 s) from a slightly higher-energy initial condition
    n_steps = 600
    n_roll = n_steps + 1
    q0, p0 = 0.0, 1.55
    ics = (q = [q0], p = [p0])
    g_traj = GeometricMachineLearning.integrate(g_nn, ics; n_points = n_roll)
    q_symp = vec(g_traj.q)
    p_symp = vec(g_traj.p)

    # Exact reference trajectory over same n_roll points (n_steps steps)
    qp_ref = pendulum_data(ics; timespan = (0.0, n_steps * Δt), timestep = Δt)
    q_ref = vec(qp_ref.q)
    p_ref = vec(qp_ref.p)

    # Unconstrained MLP rollout
    q_mlp = zeros(n_roll)
    p_mlp = zeros(n_roll)
    z = [q0, p0]
    q_mlp[1], p_mlp[1] = z[1], z[2]
    for k in 2:n_roll
        z = mlp_step(z)
        q_mlp[k], p_mlp[k] = z[1], z[2]
    end

    ts = collect(0:n_steps) .* Δt
    H0 = H(q0, p0)
    err_symp = [max(abs(H(q_symp[k], p_symp[k]) - H0) / H0, 1e-6) for k in 1:n_roll]
    err_mlp = [max(abs(H(q_mlp[k], p_mlp[k]) - H0) / H0, 1e-6) for k in 1:n_roll]

    return (;
        ts, q_ref, p_ref, q_symp, p_symp, q_mlp, p_mlp,
        err_symp, err_mlp,
        g_loss = collect(Float64, g_loss),
        mlp_loss, nepochs, Δt
    )
end

function render_sympnet(
        data, th::ThemeSpec, outdir::String;
        keyframes_only::Bool, img2webp::Union{Nothing, String} = nothing)
    webp_exe = keyframes_only ? nothing :
               (img2webp === nothing ? find_img2webp() : img2webp)
    n_total = length(data.ts)
    frame_indices = unique(round.(Int, range(1, n_total; length = 180)))
    n_frames = length(frame_indices)

    k_obs = Observable(1)
    counter_obs = @lift("step $(frame_indices[$k_obs] - 1) / $(n_total - 1)  (t = $(round(data.ts[frame_indices[$k_obs]]; digits = 1)))")

    fig = Figure(size = (960, 490), backgroundcolor = th.bg, figure_padding = (
        18, 22, 16, 16))
    leg_entries = [
        [LineElement(color = (th.ref, 0.72), linewidth = 1.8, linestyle = :dash)],
        [LineElement(color = th.geo, linewidth = 3.0)],
        [LineElement(color = th.std, linewidth = 2.6)]
    ]
    build_header!(
        fig, th,
        "Symplectic Neural Network (GSympNet) Rollout",
        "Structure-preserving GSympNet vs. unconstrained ResMLP • noisy pendulum data (Δt = $(data.Δt))",
        leg_entries,
        ["Exact orbit", "GSympNet", "ResMLP"],
        counter_obs
    )

    body = fig[2, 1:2] = GridLayout()
    colgap!(body, 22)
    rowgap!(fig.layout, 10)

    # Left panel: Phase space rollout
    ax_phase = Axis(
        body[1, 1];
        title = "Long-Time Phase-Space Rollout ($(n_total - 1) Steps)",
        xlabel = "Angle q",
        ylabel = "Momentum p",
        aspect = DataAspect()
    )
    style_axis!(ax_phase, th)
    rmax = max(
        maximum(abs, data.q_ref), maximum(abs, data.p_ref),
        maximum(abs, data.q_symp), maximum(abs, data.p_symp),
        min(maximum(abs, data.q_mlp), 3.2), min(maximum(abs, data.p_mlp), 3.2)
    ) * 1.15
    xlims!(ax_phase, -rmax, rmax)
    ylims!(ax_phase, -rmax, rmax)

    lines!(
        ax_phase, data.q_ref, data.p_ref;
        color = (th.ref, 0.65), linestyle = :dash, linewidth = 1.8
    )
    lines!(
        ax_phase,
        @lift(data.q_mlp[1:frame_indices[$k_obs]]),
        @lift(data.p_mlp[1:frame_indices[$k_obs]]);
        color = (th.std, 0.85), linewidth = 2.0
    )
    lines!(
        ax_phase,
        @lift(data.q_symp[1:frame_indices[$k_obs]]),
        @lift(data.p_symp[1:frame_indices[$k_obs]]);
        color = th.geo, linewidth = 2.4
    )
    scatter!(
        ax_phase,
        @lift([data.q_mlp[frame_indices[$k_obs]]]),
        @lift([data.p_mlp[frame_indices[$k_obs]]]);
        color = th.std, markersize = 10, strokecolor = th.bg, strokewidth = 1.2
    )
    scatter!(
        ax_phase,
        @lift([data.q_symp[frame_indices[$k_obs]]]),
        @lift([data.p_symp[frame_indices[$k_obs]]]);
        color = th.geo, markersize = 10, strokecolor = th.bg, strokewidth = 1.2
    )

    # Right column: Energy drift (top) + Training loss (bottom)
    right_col = body[1, 2] = GridLayout()
    rowgap!(right_col, 16)

    ax_err = Axis(
        right_col[1, 1];
        title = "Relative Energy Error  |H(qₙ, pₙ) − H₀| / H₀",
        xlabel = "Time t",
        ylabel = "|ΔH| / H₀",
        yscale = log10
    )
    style_axis!(ax_err, th)
    xlims!(ax_err, 0.0, data.ts[end])
    emax = max(maximum(data.err_mlp), maximum(data.err_symp), 0.5)
    ylims!(ax_err, 5e-4, 10.0^ceil(log10(min(emax, 100.0)) + 0.3))

    lines!(
        ax_err,
        @lift(data.ts[1:frame_indices[$k_obs]]),
        @lift(data.err_mlp[1:frame_indices[$k_obs]]);
        color = th.std, linewidth = 2.2
    )
    lines!(
        ax_err,
        @lift(data.ts[1:frame_indices[$k_obs]]),
        @lift(data.err_symp[1:frame_indices[$k_obs]]);
        color = th.geo, linewidth = 2.4
    )
    scatter!(
        ax_err,
        @lift([data.ts[frame_indices[$k_obs]]]),
        @lift([data.err_mlp[frame_indices[$k_obs]]]);
        color = th.std, markersize = 7.5, strokecolor = th.bg, strokewidth = 1.1
    )
    scatter!(
        ax_err,
        @lift([data.ts[frame_indices[$k_obs]]]),
        @lift([data.err_symp[frame_indices[$k_obs]]]);
        color = th.geo, markersize = 7.5, strokecolor = th.bg, strokewidth = 1.1
    )

    ax_loss = Axis(
        right_col[2, 1];
        title = "Normalized Training Loss  L(epoch) / L(1)",
        xlabel = "Epoch",
        ylabel = "L / L₁",
        yscale = log10
    )
    style_axis!(ax_loss, th)
    eps_x = collect(1:data.nepochs)
    lines!(ax_loss, eps_x, max.(data.mlp_loss ./ data.mlp_loss[1], 1e-6);
        color = (th.std, 0.85), linewidth = 1.8)
    lines!(ax_loss, eps_x, max.(data.g_loss ./ data.g_loss[1], 1e-6);
        color = th.geo, linewidth = 2.0)
    xlims!(ax_loss, 1, data.nepochs)

    colsize!(body, 1, Relative(0.49))
    colsize!(body, 2, Relative(0.51))
    rowsize!(right_col, 1, Relative(0.60))
    rowsize!(right_col, 2, Relative(0.40))

    mkpath(outdir)
    if keyframes_only
        k_obs[] = n_frames
        out = joinpath(outdir, "sympnet_pendulum_$(th.name)_keyframe.png")
        CairoMakie.save(out, fig; px_per_unit = 1.5)
        return out
    end

    out = joinpath(outdir, "sympnet_pendulum_$(th.name).webp")
    mktempdir() do frame_dir
        frame_paths = String[]
        for k in 1:n_frames
            k_obs[] = k
            fp = joinpath(frame_dir, "frame_$(lpad(k, 4, '0')).png")
            CairoMakie.save(fp, fig; px_per_unit = 1.25)
            push!(frame_paths, fp)
        end
        encode_webp(frame_paths, out, 22, webp_exe::String)
    end
    return out
end

function main(args = ARGS)
    opts = parse_args(args)
    img2webp = opts.keyframes_only ? nothing : find_img2webp()
    data = compute_sympnet_data()
    for th in (DARK_THEME, LIGHT_THEME)
        out = render_sympnet(
            data, th, opts.results_dir;
            keyframes_only = opts.keyframes_only, img2webp = img2webp)
        println("Wrote ", out, " (", round(filesize(out) / 1024; digits = 1), " KiB)")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
