module ArbZeta

using ArbNumerics
export hurwitz_zeta, dirichlet_zeta, hurwitz_zeta_2

"""
    hurwitz_zeta(s::ArbComplex{P}, a::ArbComplex{P}; prec::Int = P) -> ArbComplex{P}

Compute the Hurwitz zeta function ζ(s, a) using libarb’s
`acb_hurwitz_zeta` interface.
The precision defaults to that of `s` if not provided.
"""
function hurwitz_zeta(s::ArbComplex{P}, a::ArbComplex{P}; prec::Int = P) where {P}
    res = ArbComplex{P}()
    ccall(ArbNumerics.@libarb(acb_hurwitz_zeta),
          Cvoid,
          (Ref{ArbComplex{P}}, Ref{ArbComplex{P}}, Ref{ArbComplex{P}}, Cint),
          res, s, a, prec)
    return res
end


"""
    dirichlet_zeta(s::ArbComplex{P}; prec::Int = P) -> ArbComplex{P}

Compute the (ordinary) Dirichlet zeta function ζ(s) using libarb’s
`acb_dirichlet_zeta` interface.
The precision defaults to that of `s` if not provided.
"""
function dirichlet_zeta(s::ArbComplex{P}; prec::Int = P) where {P}
    res = ArbComplex{P}()
    ccall(ArbNumerics.@libarb(acb_dirichlet_zeta),
          Cvoid,
          (Ref{ArbComplex{P}}, Ref{ArbComplex{P}}, Cint),
          res, s, prec)
    return res
end

"""
    hurwitz_zeta_2(s::ArbComplex{P}; prec::Int = P) -> ArbComplex{P}

ζ(s, 2) = ζ(s) − 1, with `acb_dirichlet_zeta`: the series ``\\sum_{n \\ge 0} (n+2)^{-s}`` is
that of ζ without its first term for ``\\operatorname{Re} s > 1``, and both sides continue
analytically to ``s \\ne 1``. Since ``|ζ(s, 2)|`` is about ``2^{-\\operatorname{Re} s}``, ζ(s)
and the subtraction are carried at `prec + max(0, ⌈Re s⌉) + 64` bits, and the result is rounded
to `prec` bits by `acb_set_round`, which adds the rounding error to the radius.

The GKW assembly evaluates ζ(2s + t, 2) for t = 0..2K. At 3160 bits and s = 1, `hurwitz_zeta`
called on t = 0, 1, 2, … did not return at t = 150 (or t = 160) within 40 s, while single calls
take about 2 ms and the same sequence started at t = 100 completes.
"""
function hurwitz_zeta_2(s::ArbComplex{P}; prec::Int = P) where {P}
    q = prec + max(0, ceil(Int, Float64(real(s)))) + 64
    return _zeta_minus_one(ArbComplex{q}(), s, prec, q)
end

function _zeta_minus_one(z::ArbComplex{Q}, s::ArbComplex{P}, prec::Int, q::Int) where {Q, P}
    ccall(ArbNumerics.@libarb(acb_dirichlet_zeta), Cvoid,
          (Ref{ArbComplex{Q}}, Ref{ArbComplex{P}}, Clong), z, s, q)
    ccall(ArbNumerics.@libarb(acb_sub_ui), Cvoid,
          (Ref{ArbComplex{Q}}, Ref{ArbComplex{Q}}, Culong, Clong), z, z, 1, q)
    res = ArbComplex{P}()
    ccall(ArbNumerics.@libarb(acb_set_round), Cvoid,
          (Ref{ArbComplex{P}}, Ref{ArbComplex{Q}}, Clong), res, z, prec)
    return res
end

end # module
