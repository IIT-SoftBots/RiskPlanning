# --- Planar poses ---
# A pose is `(x, y, θ)`. Errors of a pose are written as the constant twist `ξ = (ρ₁, ρ₂, θ)` that produces them, in the
# frame of the body: `pose_compose(x, ξ)` moves along `ξ` for one unit of time.

"Matrix `V(θ)` with `exp(ρ, θ) = (V(θ) ρ, θ)`."
function twist_translation(θ::T) where {T}
	if abs(θ) < 1e-4
		return SMatrix{2, 2, T, 4}(1 - θ^2 / 6, θ / 2, -θ / 2, 1 - θ^2 / 6)
	end
	s, c = sincos(θ)
	return SMatrix{2, 2, T, 4}(s / θ, (1 - c) / θ, -(1 - c) / θ, s / θ)
end

"Rotation matrix."
rotation(θ::T) where {T} = (sc = sincos(θ); SMatrix{2, 2, T, 4}(sc[2], sc[1], -sc[1], sc[2]))

"Pose reached from `x` by the body twist `ξ`."
function pose_compose(x::SVector{3}, ξ::SVector{3})
	p = rotation(x[3]) * (twist_translation(ξ[3]) * SVector(ξ[1], ξ[2]))
	return SVector(x[1] + p[1], x[2] + p[2], x[3] + ξ[3])
end

"Body twist that leads from `x` to `y`, for a relative rotation smaller than π."
function pose_difference(x::SVector{3}, y::SVector{3})
	θ = rem2pi(y[3] - x[3], RoundNearest)
	ρ = twist_translation(θ) \ (rotation(x[3])' * SVector(y[1] - x[1], y[2] - x[2]))
	return SVector(ρ[1], ρ[2], θ)
end
