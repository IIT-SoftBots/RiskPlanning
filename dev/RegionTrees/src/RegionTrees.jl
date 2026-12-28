module RegionTrees

using StaticArrays
import StaticArrays: similar_type, Size
import Base: show, size, getindex, convert, parent, @pure
export Cell,
       PackedCell,
       cell_boundary,
       cell_data,
       set_cell_data!,
       split!,
       isleaf,
       findleaf,
       children,
       parent,
       child_boundary,
       HyperRectangle,
       center,
       vertices,
       faces,
       body_and_face_centers,
       AbstractRefinery,
       needs_refinement,
       refine_data,
       initial_data,
       allcells,
       allleaves,
       allparents,
       adaptivesampling!

include("twosarray.jl")
include("hyperrectangle.jl")
include("cell.jl")
include("packedcell.jl")
include("adaptivesampling.jl")

end
