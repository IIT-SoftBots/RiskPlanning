# Uncertain heading: banana law (Gaussian in exponential coordinates) and rate of turn, against simulated unicycles.
# This is a first experiment, written compactly; the counting functions are still to be moved into the package.
# Usage: julia -t auto --project=. scripts/entry_count/heading.jl <case 1..5> <runs> [time step]
using DrWatson
@quickactivate "RiskPlanning"
using LinearAlgebra, Printf, Random, RiskPlanning, StaticArrays, Statistics, Base.Threads
const EC = RiskPlanning.EntryCount
const GI = RiskPlanning.GaussianIntegrals
const J2=SA[0. -1.;1. 0.]
rot(t)=SA[cos(t) -sin(t);sin(t) cos(t)]
Vm(t)=abs(t)<1e-6 ? SA[1. -t/2;t/2 1.] : SA[sin(t)/t -(1-cos(t))/t;(1-cos(t))/t sin(t)/t]
struct Case; name; v; w; sv; sw; tau; s0; sth0; o0; ov; so; sov; qo; T; end       # nominal speed, rate of turn, noise of both, memory, initial sd, obstacle
drift(c)=SMatrix{5,5}([0 c.w 0 1 0; -c.w 0 c.v 0 0; 0 0 0 0 1; 0 0 0 -1/c.tau 0; 0 0 0 0 -1/c.tau])
function covs(c,ts)      # 5x5 covariance of (rho1,rho2,theta,dv,dw) on a fine grid
	A=drift(c); Q=Diagonal(SA[0.,0,0,2c.sv^2/c.tau,2c.sw^2/c.tau]); S=SMatrix{5,5}(Diagonal(SA[c.s0^2,c.s0^2,c.sth0^2,c.sv^2,c.sw^2])); out=typeof(S)[]; t=0.; h=1e-3
	f(S)=A*S+S*A'+Q
	for T in ts; while t<T-1e-9; d=min(h,T-t); k1=f(S); k2=f(S+d/2*k1); S+=d*k2; t+=d; end; push!(out,S); end; out
end
nominal(c,t)=(abs(c.w)<1e-9 ? SA[c.v*t,0.] : c.v/c.w*SA[sin(c.w*t),1-cos(c.w*t)], c.w*t)
const RB=box_polygon(1.2,.5); const OB=regular_polygon(Val(8),.25)
function sides(th)       # sides of R(th)*RB - OB with the arm on the robot at both ends
	R=rot(th); a=[R*v for v in RB.vertices]; b=[-v for v in OB.vertices]; out=NTuple{4,SVector{2,Float64}}[]
	ed(P)=[(P[i],P[mod1(i+1,length(P))]) for i in eachindex(P)]; sup(P,n)=P[argmax([dot(p,n) for p in P])]
	nrm(e)=(d=e[2]-e[1];SA[d[2],-d[1]]/norm(d))
	for e in ed(a); q=sup(b,nrm(e)); push!(out,(e[1]+q,e[2]+q,e[1],e[2])); end
	for e in ed(b); q=sup(a,nrm(e)); push!(out,(e[1]+q,e[2]+q,q,q)); end; out
end
# flux at one time for one heading error th, times the density of th. opts: banana law or plain linear map; rate of turn or not
function F(c,S,t,th; ns=Val(4), banana=true, turn=true, sd=sides(nominal(c,t)[2]+th))
	rb,hb=nominal(c,t); Rb=rot(hb); i=SA[1,2,4,5]; vt=S[3,3]; k=S[i,3]/vt; m=k*th; C=S[i,i]-k*k'*vt     # (rho,dv,dw) given theta
	G=Rb*(banana ? Vm(th) : SA[1. 0;0 1.]); B=SMatrix{2,4}(-G[1,1],-G[2,1],-G[1,2],-G[2,2],0,0,0,0)     # Z = ob - rb - G rho + w
	ww=c.so^2+c.sov^2*t^2+c.qo^2*t^3/3; wv=c.sov^2*t+c.qo^2*t^2/2; vv=c.sov^2+c.qo^2*t
	mz=c.o0+c.ov*t-rb+B*m; Cz=B*C*B'+ww*I; P=inv(Cz); CzT=B*C[:,SA[3,4]]                                   # cov(Z,(dv,dw))
	Kn=CzT'*P; Cn=C[SA[3,4],SA[3,4]]-Kn*CzT; Ko=wv*P; Co=vv*SMatrix{2,2}(1.,0,0,1.)-wv*Ko; Cno=-Kn*(wv*SMatrix{2,2}(1.,0,0,1.))
	hd=SA[cos(hb+th),sin(hb+th)]; pt=exp(-th^2/2vt)/sqrt(2pi*vt); dZ=1/(2pi*sqrt(det(Cz))); x,w=GI.gauss_nodes(ns); tot=0.
	for (x0,x1,a0,a1) in sd
		e=x1-x0; l=norm(e); l<1e-9 && continue; ta=e/l; n=SA[ta[2],-ta[1]]; q=1/sqrt(dot(ta,P*ta)); s0=-q^2*dot(ta,P*(x0-mz)); lo=clamp(s0-6q,0,l); hi=clamp(s0+6q,0,l)
		hi-lo<1e-12 && (lo=max(0.,min(l,s0)-4q/6); hi=min(l,max(0.,s0)+4q/6)); hi<=lo && continue
		for g in eachindex(x)
			s=lo+(hi-lo)*x[g]; X=x0+s*ta; d=X-mz; p=dZ*exp(-dot(d,P*d)/2); a=a0+(a1-a0)*(s/l)
			mn=SA[m[3],m[4]]+Kn*d; mo=Ko*d; r=turn ? dot(J2*a,n) : 0.                                  # closing = -(dO - dR - w Ja).n
			cv=SA[dot(hd,n),r]; mu=-dot(c.ov+mo,n)+(c.v+mn[1])*cv[1]+(c.w*(turn ? 1 : 0)+mn[2]*(turn ? 1 : 0))*r
			va=dot(n,Co*n)+dot(cv,Cn*cv)-2dot(cv,Cno*n); sg=sqrt(max(va,1e-14)); tot+=w[g]*(hi-lo)*p*sg*GI.mean_positive_part(mu/sg)
		end
	end; tot*pt
end
GH(n)=(E=eigen(SymTridiagonal(zeros(n),sqrt.(1:(n-1)))); (E.values,E.vectors[1,:].^2))
const HERM=Dict(n=>GH(n) for n in (1,3,5,7,9,15))
fixed(c,S,t,n;k...)=(s=sqrt(S[3,3]); (x,w)=HERM[n]; sum(w[i]*F(c,S,t,s*x[i];k...)*sqrt(2pi)*s*exp(x[i]^2/2) for i in 1:n))
function peak(c,S,t,mu,sg)     # maximum of log F and its curvature, from a warm start; 3 evaluations per step
	s=sqrt(S[3,3]); for _ in 1:2
		h=.5sg; f(z)=log(F(c,S,t,z;ns=Val(2))+1e-300); a,b,d=f(mu-h),f(mu),f(mu+h); g=(d-a)/2h; H=(d-2b+a)/h^2; H=min(H,-1/s^2/1.2); mu=clamp(mu-g/H,mu-2sg,mu+2sg); sg=clamp(1/sqrt(-H),.15s,1.1s)
	end; mu,sg
end
shifted(c,S,t,n,mu,sg)=((x,w)=HERM[n]; sum(w[i]*F(c,S,t,mu+sg*x[i];ns=Val(3))*sqrt(2pi)*sg*exp(x[i]^2/2) for i in 1:n))
reference(c,S,t)=(s=sqrt(S[3,3]); h=.1; sum(F(c,S,t,s*z;ns=Val(16)) for z in -7:h:7)*h*s)
function linear(c,S,t)      # one Gaussian for the position, heading fixed at the nominal one
	rb,hb=nominal(c,t); Rb=rot(hb); D=SMatrix{2,5}(0.,-c.w*0,0,0,0,c.v,1,0,0,0); Mp=SMatrix{2,5}(1.,0,0,1,0,0,0,0,0,0); I2=SMatrix{2,2}(1.,0,0,1.)
	P=Rb*Mp; V=Rb*D; ww=c.so^2+c.sov^2*t^2+c.qo^2*t^3/3; wv=c.sov^2*t+c.qo^2*t^2/2; vv=c.sov^2+c.qo^2*t
	J=EC.JointCovariance(SMatrix{2,2}(P*S*P'+ww*I2),SMatrix{2,2}(V*S*P'+wv*I2),SMatrix{2,2}(V*S*V'+vv*I2)); Sd=minkowski_difference(box_polygon(1.2,.5,hb),OB)
	entry_rate(GaussPoints{12}(),J,Sd,rb-(c.o0+c.ov*t),c.v*SA[cos(hb),sin(hb)]-c.ov)
end
const ON=[SA[cospi(k/4),sinpi(k/4)] for k in 0:7]; const AP=.25*cospi(1/8)
hO(n)=(m=0.; for v in OB.vertices; m=max(m,v[1]*n[1]+v[2]*n[2]); end; m)
function inside(z,th)      # separating axes of the turned rectangle and the octagon
	s,c=sincos(th); u=SA[c,s]; v=SA[-s,c]
	abs(dot(z,u))<=.6+hO(u) && abs(dot(z,v))<=.25+hO(v) || return false
	for n in ON; dot(z,n)<=.6abs(dot(n,u))+.25abs(dot(n,v))+AP || return false; end; true
end
function simulate(c,M;dt=.005)
	n=round(Int,c.T/dt); ent=Atomic{Int}(0); col=Atomic{Int}(0); st=Atomic{Int}(0); e=exp(-dt/c.tau); chunks=80
	@threads for k in 1:chunks; rng=Xoshiro(k); for _ in 1:(M÷chunks)
		x=SA[c.s0*randn(rng),c.s0*randn(rng)]; th=c.sth0*randn(rng); E0=Vm(th)*x; r=E0; dv=c.sv*randn(rng); dw=c.sw*randn(rng); o=c.o0+c.so*SA[randn(rng),randn(rng)]; ov=c.ov+c.sov*SA[randn(rng),randn(rng)]; was=false; N=0
		for i in 0:n
			z=o-r; ins=dot(z,z)<1.0 && inside(z,th+0.0)
			i==0 && ins && atomic_add!(st,1); if ins&&!was&&i>0; N+=1; end; was=ins
			dv2=e*dv+c.sv*sqrt(1-e^2)*randn(rng); dw2=e*dw+c.sw*sqrt(1-e^2)*randn(rng); thm=th+dt/2*(c.w+(dw+dw2)/2); r+=dt*(c.v+(dv+dv2)/2)*SA[cos(thm),sin(thm)]; th+=dt*(c.w+(dw+dw2)/2); dv=dv2; dw=dw2
			ov2=ov+c.qo*sqrt(dt)*SA[randn(rng),randn(rng)]; o+=dt*(ov+ov2)/2; ov=ov2
		end; atomic_add!(ent,N); N>0&&atomic_add!(col,1)
	end; end; ent[]/M,col[]/M,st[]/M
end

const DT=length(ARGS)>2 ? parse(Float64,ARGS[3]) : .005
function run(c,M)
	x,w=GI.gauss_legendre(60); ts=x*c.T; Ss=covs(c,ts); int(f)=c.T*sum(w[i]*f(Ss[i],ts[i]) for i in eachindex(ts))
	ref=int((S,t)->reference(c,S,t)); N,C,P0=simulate(c,M;dt=DT); se=sqrt(N/M)
	@printf("\n%s | heading sd at end %.0f deg | simulated entries %.5f +- %.5f, collisions %.5f, start %.1e\n",c.name,rad2deg(sqrt(Ss[end][3,3])),N,se,C,P0)
	pr(n,v)=@printf("   %-52s %.5f  = %.3f x simulated entries\n",n,v,v/N)
	pr("banana + rate of turn, 141 headings",ref)
	pr("one Gaussian, heading fixed",int((S,t)->linear(c,S,t)))
	pr("heading average, no banana, no rate of turn",int((S,t)->fixed(c,S,t,15;banana=false,turn=false,ns=Val(6))))
	pr("heading average, banana, no rate of turn",int((S,t)->fixed(c,S,t,15;turn=false,ns=Val(6))))
	for n in (3,5,9); pr("banana + turn, $n headings around zero",int((S,t)->fixed(c,S,t,n;ns=Val(3)))); end
	for n in (1,3,5); mu,sg=0.,sqrt(Ss[1][3,3]); tot=0.; for i in eachindex(ts); mu,sg=peak(c,Ss[i],ts[i],mu,sg); tot+=c.T*w[i]*shifted(c,Ss[i],ts[i],n,mu,sg); end; pr("banana + turn, $n headings around the peak",tot); end
end
base=(sv=.1,sw=.12,tau=.5,s0=.05,sth0=.03)
cases=[Case("straight, obstacle ahead to the side",1.,0.,.1,.12,.5,.05,.03,SA[4.,1.5],SA[0.,0],.1,0.,0.,7.),
	Case("straight, safer",1.,0.,.1,.08,.5,.05,.03,SA[4.,1.7],SA[0.,0],.1,0.,0.,7.),
	Case("turning (radius 4 m), obstacle inside",1.,.25,.1,.12,.5,.05,.03,SA[2.3,2.2],SA[0.,0],.1,0.,0.,7.),
	Case("turning (radius 2 m), crossing pedestrian",1.,.5,.1,.1,.5,.05,.03,SA[3.6,-1.3],SA[0.,.6],.1,.05,.08,6.),
	Case("large heading error",1.,0.,.1,.25,.6,.05,.05,SA[5.,2.6],SA[0.,0],.1,0.,0.,8.)]
k=parse(Int,ARGS[1]); run(cases[k],parse(Int,ARGS[2]))
if k==1; c=cases[1]; S=covs(c,[4.])[1]; b(f,n)=(f();minimum(@elapsed(for _ in 1:n; f(); end) for _ in 1:20)/n*1e6)
	@printf("\ntime per rate, 1 obstacle, 12 sides [us]: 9 fixed headings x 3 points %.1f; peak search + 3 headings %.1f; 51 x 51 points %.0f\n",b(()->fixed(c,S,4.,9;ns=Val(3)),200),b(()->(p=peak(c,S,4.,.1,.1);shifted(c,S,4.,3,p...)),200),51/9*b(()->fixed(c,S,4.,9;ns=Val(51),turn=false,banana=false),20)); end
