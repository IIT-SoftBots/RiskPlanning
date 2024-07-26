stanza = AxisAlignedBox(zeros(dim), [8.5 5.0])
x0 = @SVector[1.0, 4.0]
xf = @SVector[8.0, 2.0]
obstacles = StateSpaceObstacle.([AxisAlignedBox([2.5 2.0], [3.0 5.0]); AxisAlignedBox([3.5 0.0], [4.5 3.0]); AxisAlignedBox([5.0 2.5], [6.75 4.75]); AxisAlignedBox([5.0 0.0], [8.0 1.5])])
xp = MVector(SVector{2}.([[4.0; 4.5], [0.75; 2.5], [5.9; 2.1], [2.7; 1.6], [7.6; 4.5], [7.15; 2.5]])...)
sigma = MVector(SMatrix{2,2}.(Symmetric.([[0.17589100764098572 0.08245314580808022; 0.08245314580808023 0.1342030084055705] * 2, [0.0590107321710815 0.004818795745336397; 0.004818795745336397 0.052577015052094805] * 8, [0.7 0; 0 0.15], [0.09048670721344236 -0.0023787322148211263; -0.002378732214821124 0.10162581279576346] * 3, [0.14181862723803054 0.059157594850753996; 0.059157594850754 0.157535965637421] * 1.8, [0.10793082653572342 -0.04847094973442046; -0.04847094973442046 0.22102758891097213] * 1.7]))...)
#sigma = MVector(SMatrix{2,2}.([decent_covariance(2) * 1e-2 * rand(collect(5:9)) for _ in 1:length(xp)])...)
radiuses = @SVector [0.2; 0.35; 0.17; 0.27; 0.1; 0.15];
#radiuses = MVector(map(x -> rand(Uniform(0.05, 0.3)), 1:length(xp))...)
sev1 = @SVector [2.1; 0.1; 5.0; 3.5; 2.5; 2.5];
sev2 = @SVector [0.35; 5.0; 0.01; 0.27; 2.6; 1.5];


probsteering = RDProbSteering(xp, sigma, radiuses)
risksteering1 = RDRiskSteering(xp, sigma, radiuses, sev1)
risksteering2 = RDRiskSteering(xp, sigma, radiuses, sev2)
