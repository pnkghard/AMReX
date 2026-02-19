#include <AMReX.H>
#include <AMReX_EB2.H>
#include <AMReX_EBFabFactory.H>
#include <AMReX_EBMultiFabUtil.H>
#include <AMReX_ParmParse.H>
#include <AMReX_PlotFileUtil.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_VisMF.H>

using namespace amrex;

void main_main();

int main(int argc, char* argv[])
{
    amrex::Initialize(argc, argv);
    main_main();
    amrex::Finalize();
}

void main_main()
{
    // -----------------------------------------------------------------------
    // 1.  Runtime parameters
    // -----------------------------------------------------------------------
    int nx            = 64;
    int ny            = 64;
    int nz            = 64;
    int nsteps        = 1000;
    int plot_int      = 10;
    int max_grid_size = 32;
    int max_level     = 0;   // level used when building EB

    Real xmin = -1.2,  xmax = 60.0;
    Real ymin = -1.2,  ymax = 60.0;
    Real zmin = -1.2,  zmax = 25.0;
    Real dt   = 1.e-5;

    std::string stl_file  = "henchjoint.stl";
    Real        stl_scale = 1.0;
    std::vector<Real> stl_center{0.0, 0.0, 0.0};

    {
        ParmParse pp;
        pp.query("nx",            nx);
        pp.query("ny",            ny);
        pp.query("nz",            nz);
        pp.query("nsteps",        nsteps);
        pp.query("plot_int",      plot_int);
        pp.query("dt",            dt);
        pp.query("max_grid_size", max_grid_size);
        pp.query("stl_file",      stl_file);
        pp.query("stl_scale",     stl_scale);
    }

    // -----------------------------------------------------------------------
    // 2.  Set EB2 ParmParse entries BEFORE calling EB2::Build
    // -----------------------------------------------------------------------
    {
        ParmParse ppeb2("eb2");
        ppeb2.add("geom_type",           std::string("stl"));
        ppeb2.add("stl_file",            stl_file);
        ppeb2.add("stl_scale",           stl_scale);
        ppeb2.addarr("stl_center",       stl_center);
        ppeb2.add("test_marching_cubes", 1);
    }

    // -----------------------------------------------------------------------
    // 3.  Domain: indices 0..n-1, physical extent [min, max]
    //     FIX: IntVect takes cell indices (integers), NOT physical coords.
    // -----------------------------------------------------------------------
    IntVect dom_lo(AMREX_D_DECL(0,    0,    0   ));
    IntVect dom_hi(AMREX_D_DECL(nx-1, ny-1, nz-1));
    Box     domain(dom_lo, dom_hi);

    RealBox real_box({AMREX_D_DECL(xmin, ymin, zmin)},
                     {AMREX_D_DECL(xmax, ymax, zmax)});

    Array<int, AMREX_SPACEDIM> is_periodic{AMREX_D_DECL(0, 0, 0)};

    Geometry geom;
    geom.define(domain, real_box, CoordSys::cartesian, is_periodic);

    BoxArray          ba(domain);
    ba.maxSize(max_grid_size);
    DistributionMapping dm(ba);

    GpuArray<Real, AMREX_SPACEDIM> dx = geom.CellSizeArray();

    // -----------------------------------------------------------------------
    // 4.  Build EB geometry BEFORE any MultiFab / plotfile that uses it
    //     FIX: was called at the very end — EB data was never in plotfiles.
    // -----------------------------------------------------------------------
    EB2::Build(geom, max_level, max_level);

    // -----------------------------------------------------------------------
    // 5.  Create EBFArrayBoxFactory
    //     FIX: without a factory, MultiFabs are unaware of EB cuts.
    //     ngrow = {2,2,2} gives stencil room; EBSupport::full for all data.
    // -----------------------------------------------------------------------
    auto factory = makeEBFabFactory(geom, ba, dm,
                                    {2, 2, 2},
                                    EBSupport::full);

    // -----------------------------------------------------------------------
    // 6.  MultiFabs — pass *factory so EB metadata is attached
    // -----------------------------------------------------------------------
    int Nghost = 1;
    int Ncomp  = 1;

    MultiFab phi_old(ba, dm, Ncomp, Nghost, MFInfo(), *factory);
    MultiFab phi_new(ba, dm, Ncomp, Nghost, MFInfo(), *factory);

    // Zero-out covered cells so the solver never operates inside the solid
    phi_old.setVal(0.0);
    phi_new.setVal(0.0);

    Real time = 0.0;

    // -----------------------------------------------------------------------
    // 7.  Initial condition: phi = 1 + exp(-(r-0.5)^2 / 0.01)
    // -----------------------------------------------------------------------
    for (MFIter mfi(phi_old); mfi.isValid(); ++mfi)
    {
        const Box&          bx     = mfi.validbox();
        const Array4<Real>& phiOld = phi_old.array(mfi);

        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            Real x = (i + 0.5_rt) * dx[0];
            Real y = (j + 0.5_rt) * dx[1];
#if (AMREX_SPACEDIM == 2)
            Real rsquared = ((x-0.5_rt)*(x-0.5_rt) +
                             (y-0.5_rt)*(y-0.5_rt)) / 0.01_rt;
#elif (AMREX_SPACEDIM == 3)
            Real z        = (k + 0.5_rt) * dx[2];
            Real rsquared = ((x-0.5_rt)*(x-0.5_rt) +
                             (y-0.5_rt)*(y-0.5_rt) +
                             (z-0.5_rt)*(z-0.5_rt)) / 0.01_rt;
#endif
            phiOld(i, j, k) = 1.0_rt + std::exp(-rsquared);
        });
    }

    // -----------------------------------------------------------------------
    // 8.  Helper lambda: write plotfile with phi AND vfrac
    //     FIX: ParaView needs the volume-fraction field to render EB geometry.
    // -----------------------------------------------------------------------
    auto write_plotfile = [&](int step)
    {
        // Volume fraction from the factory (1 = fluid, 0 = covered)
        MultiFab vfrac(ba, dm, 1, 0, MFInfo(), *factory);
        MultiFab::Copy(vfrac, factory->getVolFrac(), 0, 0, 1, 0);

        // Bundle phi and vfrac into a single plotfile
        //   phi_old holds the current solution at this step
        MultiFab plotmf(ba, dm, 2, 0, MFInfo(), *factory);
        MultiFab::Copy(plotmf, phi_old, 0, 0, 1, 0);
        MultiFab::Copy(plotmf, vfrac,   0, 1, 1, 0);

        const std::string& pltfile =
            amrex::Concatenate("output/plt", step, 5);

        WriteSingleLevelPlotfile(pltfile, plotmf,
                                 {"phi", "vfrac"},
                                 geom, time, step);

        amrex::Print() << "  Wrote plotfile: " << pltfile << "\n";
    };

    // Initial plotfile
    if (plot_int > 0)
        write_plotfile(0);

    // -----------------------------------------------------------------------
    // 9.  Time loop
    // -----------------------------------------------------------------------
    for (int step = 1; step <= nsteps; ++step)
    {
        // Fill ghost cells (periodic boundaries — all non-periodic here,
        // so this only syncs processor boundaries)
        phi_old.FillBoundary(geom.periodicity());

        // Explicit Laplacian: phi_new = phi_old + dt * Lap(phi_old)
        for (MFIter mfi(phi_old); mfi.isValid(); ++mfi)
        {
            const Box&          bx     = mfi.validbox();
            const Array4<Real>& phiOld = phi_old.array(mfi);
            const Array4<Real>& phiNew = phi_new.array(mfi);

            // Volume fraction — skip covered cells
            const Array4<Real const>& vfrc =
                factory->getVolFrac().const_array(mfi);

            amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                // Do not update covered (solid) cells
                if (vfrc(i, j, k) == 0.0_rt) {
                    phiNew(i, j, k) = 0.0_rt;
                    return;
                }

                phiNew(i, j, k) = phiOld(i, j, k) + dt *
                    ( (phiOld(i+1,j,k) - 2.0_rt*phiOld(i,j,k) + phiOld(i-1,j,k))
                                                          / (dx[0]*dx[0])
                    + (phiOld(i,j+1,k) - 2.0_rt*phiOld(i,j,k) + phiOld(i,j-1,k))
                                                          / (dx[1]*dx[1])
#if (AMREX_SPACEDIM == 3)
                    + (phiOld(i,j,k+1) - 2.0_rt*phiOld(i,j,k) + phiOld(i,j,k-1))
                                                          / (dx[2]*dx[2])
#endif
                    );
            });
        }

        time += dt;
        MultiFab::Copy(phi_old, phi_new, 0, 0, 1, 0);

        amrex::Print() << "Advanced step " << step
                       << "  time = " << time << "\n";

        if (plot_int > 0 && step % plot_int == 0)
            write_plotfile(step);
    }

    // -----------------------------------------------------------------------
    // 10.  Memory diagnostics (unchanged from original)
    // -----------------------------------------------------------------------
    amrex::LayoutData<std::size_t> mem(ba, dm);
    phi_old.capacityOfFabs(mem);
    phi_new.capacityOfFabs(mem);

    long total_bytes = 0;
    for (amrex::MFIter mfi(mem); mfi.isValid(); ++mfi) {
        amrex::Print() << "Box " << mfi.index()
                       << " uses " << mem[mfi] << " bytes\n";
        total_bytes += mem[mfi];
    }
    amrex::Print() << "Total bytes = " << total_bytes << "\n";
}