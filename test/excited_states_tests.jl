using Rimu
using Test
using LinearAlgebra: dot, norm


@testset "excited states" begin
    ham = HubbardReal1D(BoseFS(1,1,1,1,1))
    pr = ExactDiagonalizationProblem(ham)
    result = solve(pr)
    vals = result.values
    vecs = result.vectors
    g2s = [rayleigh_quotient(G2RealCorrelator(0),vecs[i]) for i in 1:3]

    spectral_strategy = GramSchmidt(3)
    last_step=2000
    style = IsDeterministic()
    p = ProjectorMonteCarloProblem(ham; spectral_strategy, last_step, style)
    df = DataFrame(solve(p))
    energy1 = shift_estimator(df, shift="shift_r1s1", skip=1000)
    energy2 = shift_estimator(df, shift="shift_r1s2", skip=1000)
    energy3 = shift_estimator(df, shift="shift_r1s3", skip=1000)

    @test energy1.mean ≈ vals[1]
    @test energy2.mean ≈ vals[2]
    @test energy3.mean ≈ vals[3]
    @test num_spectral_states(df) == 3

    n_replicas = 2
    p = ProjectorMonteCarloProblem(ham; spectral_strategy, last_step, style, n_replicas)
    df = DataFrame(solve(p))
    energy1 = shift_estimator(df, shift="shift_r1s1", skip=1000)
    energy2 = shift_estimator(df, shift="shift_r1s2", skip=1000)
    energy3 = shift_estimator(df, shift="shift_r1s3", skip=1000)
    energy4 = shift_estimator(df, shift="shift_r2s1", skip=1000)
    energy5 = shift_estimator(df, shift="shift_r2s2", skip=1000)
    energy6 = shift_estimator(df, shift="shift_r2s3", skip=1000)

    @test energy1.mean ≈ vals[1]
    @test energy2.mean ≈ vals[2]
    @test energy3.mean ≈ vals[3]
    @test energy4.mean ≈ vals[1]
    @test energy5.mean ≈ vals[2]
    @test energy6.mean ≈ vals[3]

    @test num_overlaps(df) == 0
    @test_throws ArgumentError variational_energy_estimator(df)

    replica_strategy = AllOverlaps(n_replicas; operator=G2RealCorrelator(0), mixed_spectral_overlaps=true)
    p = ProjectorMonteCarloProblem(ham; spectral_strategy, last_step, style, replica_strategy)
    sim = solve(p)
    df = DataFrame(sim)
    @test num_replicas(df) == 2
    @test num_overlaps(sim) == 1
    @test num_overlaps(df) == 1
    for state in 1:3
        r = rayleigh_replica_estimator(df; spectral_state=state)
        @test r.f ≈ g2s[state] atol=0.01
    end
    num_olaps = length(filter(startswith(r"r[0-9]+s[0-9]+_dot"), names(df)))
    @test num_olaps == 15
end

@testset "start_at with n_spectral > 1" begin
    ham = HubbardReal1D(BoseFS(1,1,1,1,1))
    vals = solve(ExactDiagonalizationProblem(ham)).values
    addr = BoseFS(2,0,1,1,1) # not the default starting address
    n_spectral = 3

    @testset "single start_at = $(nameof(typeof(sa)))" for sa in (
        DVec(addr => 1.0, starting_address(ham) => 2.0),
        PDVec(addr => 1.0, starting_address(ham) => 2.0),
        InitiatorDVec(addr => 1.0, starting_address(ham) => 2.0),
    )
        for n_replicas in (1, 2)
            p = ProjectorMonteCarloProblem(ham; start_at=sa, n_spectral, n_replicas, last_step=10)
            sm = init(p)
            vecs = state_vectors(sm)
            @test size(vecs) == (n_replicas, n_spectral)
            for r in 1:n_replicas
                # the supplied vector is the first spectral state (copied)
                @test vecs[r, 1] == sa
                @test vecs[r, 1] !== sa
                @test typeof(vecs[r, 1]) == typeof(sa)
                # the remaining states are nonzero, mutually orthogonal and of the same type
                for i in 2:n_spectral
                    @test typeof(vecs[r, i]) == typeof(sa)
                    @test walkernumber(vecs[r, i]) > 0
                    for j in i+1:n_spectral
                        @test abs(dot(vecs[r, i], vecs[r, j])) <
                            1e-8 * norm(vecs[r, i]) * norm(vecs[r, j])
                    end
                end
            end
            @test solve!(sm).success[]
        end
    end

    @testset "matrix of start_at vectors" begin
        n_replicas = 2
        start_at = [
            DVec(BoseFS(2,0,1,1,1) => 1.0) DVec(BoseFS(0,2,1,1,1) => 1.0) DVec(BoseFS(1,1,1,1,1) => 1.0);
            DVec(BoseFS(2,1,0,1,1) => 1.0) DVec(BoseFS(1,2,0,1,1) => 1.0) DVec(BoseFS(1,1,2,0,1) => 1.0)
        ]
        p = ProjectorMonteCarloProblem(ham; start_at, n_spectral, n_replicas, last_step=10)
        sm = init(p)
        @test state_vectors(sm) == start_at
        @test solve!(sm).success[]
    end

    @testset "wrongly shaped start_at vectors" begin
        # one vector per replica is not enough with n_spectral > 1
        start_at = [DVec(addr => 1.0), DVec(addr => 2.0)]
        @test_throws ArgumentError ProjectorMonteCarloProblem(
            ham; start_at, n_spectral, n_replicas=2
        )
        # wrong shape of matrix
        start_at = [DVec(addr => 1.0) DVec(addr => 2.0)]
        @test_throws ArgumentError ProjectorMonteCarloProblem(
            ham; start_at, n_spectral, n_replicas=2
        )
        # wrong length of vector
        start_at = [DVec(addr => 1.0), DVec(addr => 2.0)]
        @test_throws ArgumentError ProjectorMonteCarloProblem(ham; start_at, n_replicas=3)
    end

    @testset "deterministic convergence from DVec" begin
        p = ProjectorMonteCarloProblem(
            ham; start_at=DVec(addr => 1.0), n_spectral, last_step=2000,
            style=IsDeterministic()
        )
        df = DataFrame(solve(p))
        for s in 1:n_spectral
            @test shift_estimator(df; shift="shift_r1s$s", skip=1000).mean ≈ vals[s]
        end
    end
end
