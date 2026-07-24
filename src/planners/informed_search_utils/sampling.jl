@inline function sample_unit_ball(::Type{SVector{N,T}}) where {N,T}
	while true
		x = SVector{N,T}(ntuple(_ -> T(2) * rand(T) - one(T), Val(N)))
		sum(abs2, x) <= one(T) && return x
	end
end

function phs_basis(e1::SVector{N,T}) where {N,T}
	basis = Vector{SVector{N,T}}(undef, N)
	basis[1] = e1
	count = 1
	for axis_idx in 1:N
		v = SVector{N,T}(ntuple(i -> i == axis_idx ? one(T) : zero(T), Val(N)))
		for i in 1:count
			v -= dot(v, basis[i]) * basis[i]
		end
		v_norm = norm(v)
		if v_norm > sqrt(eps(T))
			count += 1
			basis[count] = v / v_norm
			count == N && break
		end
	end
	return basis
end

@inline _is_sample_state_free(checker::CollisionChecker, x) = is_free_state(checker, x)
@inline _is_sample_state_free(checker::ChanceConstraintChecker, x) = is_free_state(checker.deterministic_checker, x)

function sample_euclidean_informed_state(
	state::BatchInformedSearchState,
	sampler::AbstractSampler,
	problem::PlanningProblem{N,T},
	best_cost::T;
	max_attempts::Int = 100,
) where {N,T}
	if !isfinite(best_cost)
		return sample(sampler, state, problem)
	end

	goal_center = problem.goal.region.c
	goal_radius = problem.goal.region.r
	c_max = best_cost + goal_radius
	c_min = norm(goal_center - problem.start)

	if !(isfinite(c_max) && c_max > zero(T)) || c_max < c_min
		return sample(sampler, state, problem)
	end

	center = (problem.start + goal_center) / T(2)
	a_major = c_max / T(2)
	a_minor = c_min <= sqrt(eps(T)) ? a_major : sqrt(max(c_max^2 - c_min^2, zero(T))) / T(2)
	basis = c_min <= sqrt(eps(T)) ? nothing : phs_basis((goal_center - problem.start) / c_min)

	for _ in 1:max_attempts
		u = sample_unit_ball(SVector{N,T})
		x = if basis === nothing
			center + a_major * u
		else
			offset = a_major * u[1] * basis[1]
			for i in 2:N
				offset += a_minor * u[i] * basis[i]
			end
			center + offset
		end

		x in problem.workspace || continue
		_is_sample_state_free(problem.checker, x) && return x
	end

	return sample(sampler, state, problem)
end

function sample_batch!(
	state::BatchInformedSearchState{N,T},
	sampler::AbstractSampler,
	problem::PlanningProblem{N,T},
	n_samples::Int;
	include_goal_sample::Bool = true,
	use_informed_sampling::Bool = false,
	best_cost::T = T(Inf),
) where {N,T}
	first_idx = length(state.samples) + 1
	remaining = n_samples

	if include_goal_sample && remaining > 0
		push!(state.samples, rand(problem.goal))
		push!(state.sample_active, true)
		remaining -= 1
	end

	for _ in 1:remaining
		x = if use_informed_sampling
			sample_euclidean_informed_state(state, sampler, problem, best_cost)
		else
			sample(sampler, state, problem)
		end
		push!(state.samples, x)
		push!(state.sample_active, true)
	end

	return first_idx:length(state.samples)
end

function make_sample_finder(::BatchInformedSearchState{N,T}, workspace) where {N,T}
	return make_bucket_ntree_finder(SVector{N,T}[], workspace)
end

function index_sample_batch!(sample_finder, state::BatchInformedSearchState, sample_indices)
	for sample_idx in sample_indices
		update_finder!(sample_finder, state.samples[sample_idx], sample_idx, state.samples)
	end
	return sample_finder
end

function consume_sample!(sample_finder, state::BatchInformedSearchState, sample_idx::Int)
	state.sample_active[sample_idx] || return false
	state.sample_active[sample_idx] = false
	return delete_from_finder!(sample_finder, state.samples[sample_idx], sample_idx, state.samples)
end
