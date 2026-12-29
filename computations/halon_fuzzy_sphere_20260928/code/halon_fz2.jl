# Fuzzy-sphere O(2) halon with FuzzifiED / ITensor DMRG.
# Same model and site layout as an earlier script; new: bulk field h0 and impurity coupling h
# as arguments, one shared set of sites per (N_orb, h0) so that several h share the bulk states, bond-dimension
# ladder with a record per (state, D), more states (bulk J, phi, t, S; Q = 2; transverse spin 1), and a post step
# with g at every D, C-parity diagnostics and a Rayleigh-Ritz refinement of the excited states.
#
#   julia halon_fz2.jl edcheck NM H0 H                      ED energies of all sectors (small NM)
#   julia halon_fz2.jl prep    NM H0 PATH H1,H2,...          sites + MPOs  (H_b, H_pp_<tag>, H_p0_<tag>)
#   julia halon_fz2.jl state   NM H0 PATH H TASKS DIMS       TASKS comma list, run in order; DIMS comma list
#   julia halon_fz2.jl post    NM H0 PATH H DIMS             writes PATH/post_<tag>.txt
#
# Orbitals: [S_up, S_dn] + bulk (m-major, flavour fastest; 1:+, 2:-, 3:0) + [N_up, N_dn].
# Impurity = one fermion in an (up, dn) pair.  H_imp = h [S^- phi_+ + S^+ phi_-] at the pole orbital,
# phi_+ = c^dag_+ c_0 + c^dag_0 c_-.  Bulk (Guo-Zhou-Wei-He 2512.02234): n n - 0.270 V.Lap V + h0 n_0.
using FuzzifiED, ITensors, ITensorMPS, HDF5, LinearAlgebra, Printf
FuzzifiED.ElementType = Float64

const mode = ARGS[1]
const nm = parse(Int, ARGS[2])
const h0 = parse(Float64, ARGS[3])
const nf = 3
const nob = nm * nf
const no = nob + 4
const sU, sD, nU, nD = 1, 2, no - 1, no
const EPS = 1.0      # penalty freezing a decoupled impurity (it is exactly decoupled, so no bias)
ob(m, f) = 2 + (m - 1) * nf + f
htag(h) = "h" * replace(@sprintf("%g", h), "." => "p")

function qnds()
    ne = fill(1, no)
    lz = vcat([0, 0], [2 * ((o - 1) ÷ nf) - (nm - 1) for o = 1:nob], [0, 0])
    q2 = vcat([1, -1], [f == 1 ? 2 : (f == 2 ? -2 : 0) for m = 1:nm for f = 1:nf], [1, -1])
    niS = vcat([1, 1], zeros(Int, nob), [0, 0])
    niN = vcat([0, 0], zeros(Int, nob), [1, 1])
    return [QNDiag("Ne", ne), QNDiag("Lz", lz), QNDiag("Q2", q2), QNDiag("NiS", niS), QNDiag("NiN", niN)]
end

function bulk_terms()
    FuzzifiED.ObsNormRadSq = nm
    mat_0 = diagm([0.0, 0.0, 1.0])
    mat_V = [[0 0 1; 0 0 1; 1 1 0] / √2, [0 0 -1; 0 0 1; 1 -1 0] * im / √2]
    obs_ne = GetDensityObs(nm, nf)
    obs_V = GetDensityObs.(nm, nf, mat_V)
    tms = SimplifyTerms(GetIntegral(obs_ne' * obs_ne) - 0.270 * GetIntegral(obs_V' * Laplacian.(obs_V))
                        + h0 * GetPolTerms(nm, nf, mat_0))
    # shift bulk orbitals by the two south-impurity sites
    return [Term(t.coeff, [isodd(i) ? t.cstr[i] : (t.cstr[i] < 0 ? t.cstr[i] : t.cstr[i] + 2) for i in eachindex(t.cstr)]) for t in tms]
end

function imp_terms(h, m, fU, fD)
    o1, o2, o3 = ob(m, 1), ob(m, 2), ob(m, 3)
    return [Term(h, [1, fD, 0, fU, 1, o1, 0, o3]), Term(h, [1, fD, 0, fU, 1, o3, 0, o2]),
            Term(h, [1, fU, 0, fD, 1, o3, 0, o1]), Term(h, [1, fU, 0, fD, 1, o2, 0, o3])]
end
pin(o) = [Term(EPS, [1, o, 0, o])]

function ham_terms(kind::String, h::Float64)
    tb = bulk_terms()
    kind == "b"  && return SimplifyTerms(vcat(tb, pin(nU), pin(sD)))                       # N frozen down, S frozen up
    kind == "pp" && return SimplifyTerms(vcat(tb, imp_terms(h, nm, nU, nD), imp_terms(h, 1, sU, sD)))
    kind == "p0" && return SimplifyTerms(vcat(tb, imp_terms(h, nm, nU, nD), pin(sD)))      # S frozen up
    error("unknown kind $kind")
end

# name => (kind, Lz2, Q2, projected states, excited-state protocol)
const TASKS = Dict(
    "b00"  => ("b", 0, 0, String[], false), "bT" => ("b", 4, 0, String[], false), "bJ" => ("b", 2, 0, String[], false),
    "bphi" => ("b", 0, 2, String[], false), "bt" => ("b", 0, 4, String[], false), "bS" => ("b", 0, 0, ["b00"], true),
    "pp0"  => ("pp", 0, 0, String[], false),
    "ex1"  => ("pp", 0, 0, ["pp0"], true), "ex2" => ("pp", 0, 0, ["pp0", "ex1"], true),
    "ex3"  => ("pp", 0, 0, ["pp0", "ex1", "ex2"], true), "ex4" => ("pp", 0, 0, ["pp0", "ex1", "ex2", "ex3"], true),
    "ppQ1" => ("pp", 0, 2, String[], false), "ppQ2" => ("pp", 0, 4, String[], false),
    "M1a"  => ("pp", 2, 0, String[], false), "M1b" => ("pp", 2, 0, ["M1a"], true), "M1c" => ("pp", 2, 0, ["M1a", "M1b"], true),
    "p0m"  => ("p0", 0, 0, String[], false), "p0h" => ("p0", 0, 2, String[], false), "p03h" => ("p0", 0, 4, String[], false),
    "p0hx" => ("p0", 0, 2, ["p0h"], true))
isbulk(task) = TASKS[task][1] == "b"
sid(task, tag) = isbulk(task) ? task : tag * "_" * task
hid(kind, tag) = kind == "b" ? "H_b" : "H_" * kind * "_" * tag

function init_occ(task)
    kind, lz2, q2, _, _ = TASKS[task]
    occ = zeros(Int, no)
    for m = 1:nm
        occ[ob(m, 3)] = 1
    end
    if lz2 == 4
        occ[ob(1, 3)] = 0; occ[ob(3, 1)] = 1; occ[ob(5, 3)] = 0; occ[ob(5, 2)] = 1
    elseif lz2 == 2
        occ[ob(1, 3)] = 0; occ[ob(2, 1)] = 1; occ[ob(4, 3)] = 0; occ[ob(4, 2)] = 1
    end
    mc = nm ÷ 2 + 1
    plus(m) = (occ[ob(m, 3)] = 0; occ[ob(m, 1)] = 1)
    if kind == "b"                      # impurity charge 0
        occ[nD] = 1; occ[sU] = 1
        q2 >= 2 && plus(mc)
        q2 >= 4 && plus(mc - 1)
    elseif kind == "pp"
        occ[nU] = 1
        if q2 == 0
            occ[sD] = 1
        else
            occ[sU] = 1
            q2 >= 4 && plus(mc)
        end
    else                                # p0: south frozen up
        occ[sU] = 1
        if q2 == 0
            occ[nD] = 1
        else
            occ[nU] = 1
            q2 >= 4 && plus(nm)
        end
    end
    return occ
end
sector_vals(task) = [nm + 2, TASKS[task][2], TASKS[task][3], 1, 1]

function mpo_method()
    get(ENV, "HALON_MPO", "new") == "plain" && return MPO
    Base.eval(Main, :(using ITensorMPOConstruction))
    M = Base.invokelatest(getproperty, Main, :ITensorMPOConstruction)
    mpo_new = Base.invokelatest(getproperty, M, :MPO_new)
    op_info = Base.invokelatest(getproperty, M, :OpInfo)
    return function (os, sites)
        cache = [[Base.invokelatest(op_info, ITensors.Op(nm_, n), sites[n]) for nm_ in ["I", "C", "Cdag", "N"]] for n in eachindex(sites)]
        Base.invokelatest(mpo_new, os, sites; basis_op_cache_vec = cache, output_level = 0, check_for_errors = false)
    end
end

read_sites(path) = h5open(f -> read(f, "sites", Vector{<:Index}), path * "sites.h5", "r")
function read_mpo(path, id)
    h5open(f -> read(f, "mpo", MPO), path * "op_$(id).h5", "r")
end
function read_state(path, id, D)
    h5open(path * "st_$(id).h5", "r") do f
        key = "st_d$(D)"
        haskey(f, key) || return nothing
        return (read(f, "E_d$(D)"), read(f, key, MPS))
    end
end

# observer: records energy and maximal truncation error of every sweep, stops on |dE| < e_tol
mutable struct RecObserver <: AbstractObserver
    e_tol::Float64
    e_last::Float64
    maxerr::Float64
    log::Vector{Tuple{Int, Float64, Float64}}
end
RecObserver(e_tol) = RecObserver(e_tol, 1000.0, 0.0, Tuple{Int, Float64, Float64}[])
function ITensorMPS.measure!(o::RecObserver; kwargs...)
    spec = get(kwargs, :spec, nothing)
    if spec !== nothing
        o.maxerr = max(o.maxerr, spec.truncerr)
    end
end
function ITensorMPS.checkdone!(o::RecObserver; kwargs...)
    sw, energy = kwargs[:sweep], kwargs[:energy]
    push!(o.log, (sw, energy, o.maxerr))
    o.maxerr = 0.0
    done = abs(energy - o.e_last) < o.e_tol
    o.e_last = energy
    return done
end

function run_state(path, tag, task, sites, H, dims)
    kind, lz2, q2, proj0, excited = TASKS[task]
    id = sid(task, tag)
    proj = [sid(p, tag) for p in proj0]
    occ = init_occ(task)
    krylov = parse(Int, get(ENV, "HALON_KRYLOV", "4"))
    opts = Dict(:eigsolve_krylovdim => krylov)
    if excited
        st0 = try
            random_mps(sites, string.(occ); linkdims = 16)
        catch
            randomMPS(sites, string.(occ); linkdims = 16)
        end
        noise0 = [1e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5]
        noise = [1e-5, 1e-6, 1e-7, 1e-8, 0.0]
        nsw = parse(Int, get(ENV, "HALON_NSW_EX", "10"))
    else
        st0 = MPS(sites, string.(occ))
        noise0 = [1e-4, 3e-5, 1e-5, 3e-6, 1e-6, 3e-7]
        noise = [1e-7, 1e-8, 0.0]            # warm-started rounds: two noisy sweeps, then clean ones
        nsw = parse(Int, get(ENV, "HALON_NSW", "6"))
    end
    etol = parse(Float64, get(ENV, "HALON_ETOL", "3e-9"))
    rec = open(path * "rec_$(id).txt", "a")   # one record file per state (NFS appends from several jobs collide)
    t0 = time()
    E, st = SweepOne(id, H, st0, 0; path, proj, cutoff = [1e-10], maxdim = [10, 20, 50, 100, 200, 500],
                     nsweeps = 6, noise = noise0, e_tol = 0.0, dmrg_options = opts)
    for D in dims
        have = isfile(path * "st_$(id).h5") && h5open(f -> haskey(f, "st_d$(D)"), path * "st_$(id).h5", "r")
        obs = RecObserver(etol)
        t1 = time()
        E, st = SweepOne(id, H, st, D; path, proj, e_tol = etol, cutoff = [1e-10], noise, nsweeps = nsw,
                         observer = obs, dmrg_options = opts)
        if !have && !isempty(obs.log)
            n = length(obs.log)
            dE = n >= 2 ? obs.log[end][2] - obs.log[end - 1][2] : NaN
            @printf(rec, "R %s D %d E %.14f maxdim %d truncerr %.3e nsweeps %d dE_last %.3e secs %.0f threads %d\n",
                    id, D, E, maxlinkdim(st), obs.log[end][3], n, dE, time() - t1, Threads.nthreads())
            flush(rec)
        end
    end
    h5open(path * "st_$(id).h5", "cw") do f
        haskey(f, "st_fin") && delete_object(f, "st_fin")
        haskey(f, "E_fin") && delete_object(f, "E_fin")
        write(f, "st_fin", st); write(f, "E_fin", E)
    end
    @printf(rec, "F %s E %.14f maxdim %d secs %.0f\n", id, E, maxlinkdim(st), time() - t0)
    close(rec)
    return E, st
end

# diagnostic one-body operators (both poles): C-odd S^z; C-even n_0; transverse-spin-1 hops near the poles
sz_terms() = [Term(0.5, [1, nU, 0, nU]), Term(-0.5, [1, nD, 0, nD]), Term(0.5, [1, sU, 0, sU]), Term(-0.5, [1, sD, 0, sD])]
# S^z_N - S^z_S: the pole exchange (pi rotation about a transverse axis) reverses the line, so the uniform S^z
# insertion on the line is the antisymmetric combination on the sphere; the lowest C-odd state couples to this one
sza_terms() = [Term(0.5, [1, nU, 0, nU]), Term(-0.5, [1, nD, 0, nD]), Term(-0.5, [1, sU, 0, sU]), Term(0.5, [1, sD, 0, sD])]
n0_terms() = [Term(1.0, [1, ob(nm, 3), 0, ob(nm, 3)]), Term(1.0, [1, ob(1, 3), 0, ob(1, 3)])]
hop_even() = [Term(1.0, [1, ob(nm, f), 0, ob(nm - 1, f)]) for f = 1:3]                                  # Lz2 +2, C-even
hop_odd() = [Term(1.0, [1, ob(nm, 1), 0, ob(nm - 1, 1)]), Term(-1.0, [1, ob(nm, 2), 0, ob(nm - 1, 2)])]  # Lz2 +2, C-odd

function setup_threads()
    if Threads.nthreads() > 1
        ITensors.enable_threaded_blocksparse(true)
        BLAS.set_num_threads(1)
        try
            ITensors.NDTensors.Strided.disable_threads()
        catch
        end
    end
end

if mode == "edcheck"
    h = parse(Float64, ARGS[4])
    qnd = qnds()
    for task in ("b00", "bT", "bJ", "bphi", "bt", "pp0", "ppQ1", "ppQ2", "M1a", "p0m", "p0h", "p03h")
        kind = TASKS[task][1]
        cfs = Confs(no, sector_vals(task), qnd)
        bs = Basis(cfs)
        mat = OpMat(Operator(bs, ham_terms(kind, h)))
        enrg, st = GetEigensystem(mat, 5)
        @printf("EDCHECK nm=%d h=%g h0=%g %s dim=%d E=%s\n", nm, h, h0, task, cfs.ncf, string(round.(real.(enrg), digits = 10)))
    end
elseif mode == "prep"
    path = rstrip(ARGS[4], '/') * "/"
    hs = parse.(Float64, split(ARGS[5], ","))
    mkpath(path)
    sites = if isfile(path * "sites.h5")
        read_sites(path)
    else
        s = GetSites(qnds())
        h5open(f -> write(f, "sites", s), path * "sites.h5", "w")
        s
    end
    meth = mpo_method()
    @time "MPO H_b" GetMPO("H_b", ham_terms("b", 0.0), sites; path, mpo_method = meth)
    for h in hs, kind in ("pp", "p0")
        @time "MPO $kind $h" GetMPO(hid(kind, htag(h)), ham_terms(kind, h), sites; path, mpo_method = meth)
    end
    for (nmo, tms) in (("Sz", sz_terms()), ("N0", n0_terms()), ("HopE", hop_even()), ("HopO", hop_odd()))
        GetMPO(nmo, SimplifyTerms(tms), sites; path, mpo_method = MPO)
    end
elseif mode == "state"
    setup_threads()
    path = rstrip(ARGS[4], '/') * "/"
    h = parse(Float64, ARGS[5]); tag = htag(h)
    tasks = String.(split(ARGS[6], ","))
    dims = parse.(Int, split(ARGS[7], ","))
    sites = read_sites(path)
    for task in tasks
        kind = TASKS[task][1]
        H = read_mpo(path, hid(kind, tag))
        @printf("STATE %s nm=%d h=%g h0=%g dims=%s threads=%d\n", sid(task, tag), nm, h, h0, string(dims), Threads.nthreads()); flush(stdout)
        run_state(path, tag, task, sites, H, dims)
    end
elseif mode == "post"
    setup_threads()
    path = rstrip(ARGS[4], '/') * "/"
    h = parse(Float64, ARGS[5]); tag = htag(h)
    dims = parse.(Int, split(ARGS[6], ","))
    out = open(path * "post_$(tag).txt", "w")
    Hpp = read_mpo(path, hid("pp", tag))
    sites = read_sites(path)
    getop(nmo, tms) = GetMPO(nmo, SimplifyTerms(tms), sites; path, mpo_method = MPO)
    Sz, N0, HopE, HopO = getop("Sz", sz_terms()), getop("N0", n0_terms()), getop("HopE", hop_even()), getop("HopO", hop_odd())
    SzA = getop("SzA_" * tag, sza_terms())      # per-tag file name: post jobs of different h may run at the same time
    for D in dims
        get_st(task) = isfile(path * "st_$(sid(task, tag)).h5") ? read_state(path, sid(task, tag), D) : nothing
        # energies
        for task in sort(collect(keys(TASKS)))
            r = get_st(task)
            r === nothing && continue
            n0 = sum(expect(r[2], "N"; sites = [ob(m, 3) for m = 1:nm]))
            @printf(out, "E D %d %s %.14f maxdim %d N0 %.10f\n", D, task, r[1], maxlinkdim(r[2]), n0)
        end
        # g function
        b, p, q = get_st("b00"), get_st("p0m"), get_st("pp0")
        if b !== nothing && p !== nothing && q !== nothing
            o1 = inner(p[2], b[2]); o2 = inner(p[2], q[2])
            @printf(out, "G D %d ov_p000 %.12f ov_p0pp %.12f g %.12f\n", D, o1, o2, (o1 / o2)^2)
        end
        # two-pole Q = 0, M = 0: parity diagnostics and Rayleigh-Ritz in the span of the DMRG states
        names = [t for t in ("pp0", "ex1", "ex2", "ex3", "ex4") if get_st(t) !== nothing]
        if length(names) >= 2
            sts = [get_st(t)[2] for t in names]
            n = length(sts)
            S = [inner(sts[i], sts[j]) for i = 1:n, j = 1:n]
            Hm = [inner(sts[i]', Hpp, sts[j]) for i = 1:n, j = 1:n]
            S = (S + S') / 2; Hm = (Hm + Hm') / 2
            w, U = eigen(Hermitian(Hm), Hermitian(S))
            @printf(out, "RR D %d M0 states %s E_rr %s\n", D, join(names, ","), join([@sprintf("%.14f", x) for x in w], ","))
            szm = [inner(sts[i]', Sz, sts[1]) for i = 1:n]; n0m = [inner(sts[i]', N0, sts[1]) for i = 1:n]
            sam = [inner(sts[i]', SzA, sts[1]) for i = 1:n]
            for i = 1:n
                @printf(out, "P D %d %s <k|Sz|0> %.4e <k|N0|0> %.4e <k|SzA|0> %.4e ovl0 %.3e\n", D, names[i], szm[i], n0m[i], sam[i], S[i, 1])
            end
            # parity content of the Rayleigh-Ritz vectors (matrix elements with the refined ground state)
            for k = 1:n
                a = sum(U[i, k] * U[j, 1] * inner(sts[i]', Sz, sts[j]) for i = 1:n, j = 1:n)
                c = sum(U[i, k] * U[j, 1] * inner(sts[i]', N0, sts[j]) for i = 1:n, j = 1:n)
                @printf(out, "PR D %d rr%d E %.14f <k|Sz|0> %.4e <k|N0|0> %.4e\n", D, k - 1, w[k], a, c)
            end
        end
        # transverse spin 1
        names1 = [t for t in ("M1a", "M1b", "M1c") if get_st(t) !== nothing]
        if !isempty(names1) && q !== nothing
            sts = [get_st(t)[2] for t in names1]
            n = length(sts)
            S = [inner(sts[i], sts[j]) for i = 1:n, j = 1:n]
            Hm = [inner(sts[i]', Hpp, sts[j]) for i = 1:n, j = 1:n]
            S = (S + S') / 2; Hm = (Hm + Hm') / 2
            w, U = eigen(Hermitian(Hm), Hermitian(S))
            @printf(out, "RR D %d M1 states %s E_rr %s\n", D, join(names1, ","), join([@sprintf("%.14f", x) for x in w], ","))
            for i = 1:n
                a = inner(sts[i]', HopE, q[2]); c = inner(sts[i]', HopO, q[2])
                @printf(out, "P1 D %d %s <k|HopE|0> %.4e <k|HopO|0> %.4e\n", D, names1[i], a, c)
            end
            for k = 1:n
                a = sum(U[i, k] * inner(sts[i]', HopE, q[2]) for i = 1:n)
                c = sum(U[i, k] * inner(sts[i]', HopO, q[2]) for i = 1:n)
                @printf(out, "PR1 D %d rr%d E %.14f <k|HopE|0> %.4e <k|HopO|0> %.4e\n", D, k - 1, w[k], a, c)
            end
        end
        # bulk S by Rayleigh-Ritz is not needed (single projected state)
        flush(out)
    end
    close(out)
    println("post done")
end
