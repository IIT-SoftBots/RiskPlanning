module ScriptDisplay

export display_interactive

"Open a GLMakie window only when an interactive analysis is requested."
function display_interactive(figure)
	if !isdefined(@__MODULE__, :GLMakie)
		@eval import GLMakie
	end
	return Base.invokelatest() do
		GLMakie.activate!()
		display(GLMakie.Screen(), figure)
	end
end

end
