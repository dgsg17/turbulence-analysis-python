import numpy as np
import struct


############################################
def readdns(filename, scalar=0):
    rlam = 0.0
    spanv = 0.0

    # Open file
    with open(filename, 'rb') as fid:
        eol = struct.unpack('i', fid.read(4))[0]

        if eol == 24:
            print(f"\nReading {filename} on little endian format in single precision")
            prec = 'f'  # float32
        elif eol == 44:
            print(f"\nReading {filename} on little endian format in double precision")
            prec = 'd'  # float64
        else:
            fid.close()
            print(f"\nReading {filename} on big endian format")
            with open(filename, 'rb') as fid:
                eol = struct.unpack('>q', fid.read(8))[0]
                if eol == 24:
                    print(f"\nReading {filename} on big endian format in single precision")
                    prec = '>f'  # big-endian float32
                elif eol == 44:
                    print(f"\nReading {filename} on big endian format in double precision")
                    prec = '>d'  # big-endian float64
                else:
                    raise ValueError('Could not read in little or big endian!')

        # Read Reynolds number and other parameters
        Re = struct.unpack(prec, fid.read(8 if prec == 'd' else 4))[0]
        pou = struct.unpack('i', fid.read(4))[0]
        length = np.fromfile(fid, dtype=prec, count=4)
        if scalar != 0:
            vscal = np.fromfile(fid, dtype=prec, count=2 * scalar)

        eol = np.fromfile(fid, dtype='i', count=2)
        storl = np.fromfile(fid, dtype='i', count=4)
        eol = np.fromfile(fid, dtype='i', count=2)
        flowtype = struct.unpack('i', fid.read(4))[0]
        dstar = struct.unpack(prec, fid.read(8 if prec == 'd' else 4))[0]
        eol = np.fromfile(fid, dtype='i', count=1)

        if flowtype == -1:
            rlam = struct.unpack(prec, fid.read(8 if prec == 'd' else 4))[0]
            eol = np.fromfile(fid, dtype='i', count=1)
            print('rlam=', rlam)
        elif flowtype == -2:
            rlam = struct.unpack(prec, fid.read(8 if prec == 'd' else 4))[0]
            spanv = struct.unpack(prec, fid.read(8 if prec == 'd' else 4))[0]
            eol = np.fromfile(fid, dtype='i', count=1)
            print('rlam, spanv=', rlam, spanv)
        elif flowtype >= 4:
            boundparam = np.fromfile(fid, dtype=prec, count=4)
            eol = np.fromfile(fid, dtype='i', count=1)
            bstart, blength, rlam, spanv = boundparam
            print('bstart, blength, rlam, spanv =', bstart, blength, rlam, spanv)

        print(f"Re:{Re}, Flowtype:{flowtype} Nx:{storl[0]} Ny:{storl[1]} Nz:{storl[2]}\n")

        # Define parameters
        NNx = storl[0] // 2
        NNy = storl[1]
        NNz = storl[2]
        Re = Re * dstar
        Lx = length[0] / dstar
        Lz = length[1] / dstar
        Ly = 2 / dstar
        t = length[2] / dstar

        # Read velocity field
        if prec == 'f':
            Nx_read = NNx + 1

            def read_component(fid):
                tmp = np.fromfile(fid, dtype=np.float32, count=Nx_read * 2 * NNz * NNy)
                tmp = np.reshape(tmp, (2 * Nx_read, NNy, NNz), order='F')
                tmp = np.delete(tmp, [0, -1], axis=0)  # Remove odd ball
                tmp = tmp.reshape((2, NNx, NNy, NNz), order='F')
                tmp = np.transpose(tmp, (0, 1, 3, 2))
                return tmp[0], tmp[1]
        else:
            Nx_read = NNx + 0.5
            fid.seek(-4, 1)  # Rewind 4 bytes

            def read_component(fid):
                tmp = np.fromfile(fid, dtype=np.float64, count=int(Nx_read * 2 * NNz * NNy))
                tmp = np.reshape(tmp, (int(2 * Nx_read), NNy, NNz), order='F')
                tmp = np.delete(tmp, [0], axis=0)  # Remove odd ball
                tmp = tmp.reshape((2, NNx, NNy, NNz), order='F')
                tmp = np.transpose(tmp, (0, 1, 3, 2))
                return tmp[0], tmp[1]
        print('prec=', prec)
        print(" - Reading u")
        rlu, ilu = read_component(fid)
        print(" - Reading v")
        rlv, ilv = read_component(fid)
        print(" - Reading w")
        rlw, ilw = read_component(fid)

        fid.close()

    # Scale factor and initial padding
    scale = 1 / dstar
    padx = 0
    padz = 0
    NxF = 2 * NNx
    NzF = NNz

    # Spatial grids in x, z, and y directions
    xF = np.reshape(Lx / NxF * np.arange(-NxF // 2, NxF // 2 + 1), (-1, 1))
    zF = np.reshape(Lz / NzF * np.arange(-NzF // 2, NzF // 2 + 1), (-1, 1))
    yF = np.reshape(scale * (1 + np.cos(np.pi * np.linspace(0, 1, NNy))), (-1, 1))
    xF = -xF[0] + xF

    # Wavenumber vectors
    kxvec = np.linspace(0, 2 * np.pi / Lx * (NNx - 1), NNx)
    kzvec = np.linspace(0, 2 * np.pi / Lz * (NNz // 2 - 1), NNz // 2)
    kzvec = np.concatenate([kzvec, -np.flip(kzvec[0:]) - 1.0])

    xs = Lx / 2.0
    zs = 0.0

    # Precompute cosine and sine terms
    argx = -xs * kxvec
    argx = np.reshape(argx, (-1, 1))
    cx = np.cos(argx)
    sx = np.sin(argx)

    argz = -zs * kzvec
    argz = np.reshape(argz, (1, -1))

    ca = cx * np.cos(argz) - sx * np.sin(argz)
    sa = cx * np.sin(argz) + sx * np.cos(argz)

    ca = np.expand_dims(ca, axis=2)
    sa = np.expand_dims(sa, axis=2)

    def convert_this(rlu, ilu, ca0, sa0):
        hr0 = rlu * ca0 - ilu * sa0
        ilu = ilu * ca0 + rlu * sa0
        rlu = hr0
        return rlu, ilu

    rlu, ilu = convert_this(rlu, ilu, ca, sa)
    rlv, ilv = convert_this(rlv, ilv, ca, sa)
    rlw, ilw = convert_this(rlw, ilw, ca, sa)

    # Reshape velocity fields
    u = np.reshape(rlu + (1j * ilu), (NNx, NNz, NNy), order='F')
    v = np.reshape(rlv + (1j * ilv), (NNx, NNz, NNy), order='F')
    w = np.reshape(rlw + (1j * ilw), (NNx, NNz, NNy), order='F')

    # Concatenate components on the 3rd dimension
    vel = np.stack([u, v, w], axis=-1)

    # Remove the odd ball
    vel = np.concatenate([vel[:, :NNz // 2, :], vel[:, NNz // 2 + 1:, :]], axis=1)

    N = vel.shape
    vel = np.reshape(vel, (N[0], N[1], -1), order='F')

    return vel, xF, yF, zF, Lx, Ly, Lz, t, Re, flowtype, dstar, pou, rlam, spanv


############################################
# ST: it is stupid coding to repeat the previous one, but I don't care
def readdns_p(filename, scalar=0):
    rlam = 0.0
    spanv = 0.0

    # Open file
    with open(filename, 'rb') as fid:
        eol = struct.unpack('i', fid.read(4))[0]

        if eol == 24:
            print(f"\nReading {filename} on little endian format in single precision")
            prec = 'f'  # float32
        elif eol == 44:
            print(f"\nReading {filename} on little endian format in double precision")
            prec = 'd'  # float64
        else:
            fid.close()
            print(f"\nReading {filename} on big endian format")
            with open(filename, 'rb') as fid:
                eol = struct.unpack('>q', fid.read(8))[0]
                if eol == 24:
                    print(f"\nReading {filename} on big endian format in single precision")
                    prec = '>f'  # big-endian float32
                elif eol == 44:
                    print(f"\nReading {filename} on big endian format in double precision")
                    prec = '>d'  # big-endian float64
                else:
                    raise ValueError('Could not read in little or big endian!')

        # Read Reynolds number and other parameters
        Re = struct.unpack(prec, fid.read(8 if prec == 'd' else 4))[0]
        pou = struct.unpack('i', fid.read(4))[0]
        length = np.fromfile(fid, dtype=prec, count=4)
        if scalar != 0:
            vscal = np.fromfile(fid, dtype=prec, count=2 * scalar)

        eol = np.fromfile(fid, dtype='i', count=2)
        storl = np.fromfile(fid, dtype='i', count=4)
        eol = np.fromfile(fid, dtype='i', count=2)
        flowtype = struct.unpack('i', fid.read(4))[0]
        dstar = struct.unpack(prec, fid.read(8 if prec == 'd' else 4))[0]
        eol = np.fromfile(fid, dtype='i', count=1)

        if flowtype == -1:
            rlam = struct.unpack(prec, fid.read(8 if prec == 'd' else 4))[0]
            eol = np.fromfile(fid, dtype='i', count=1)
            print('rlam=', rlam)
        elif flowtype == -2:
            rlam = struct.unpack(prec, fid.read(8 if prec == 'd' else 4))[0]
            spanv = struct.unpack(prec, fid.read(8 if prec == 'd' else 4))[0]
            eol = np.fromfile(fid, dtype='i', count=1)
            print('rlam, spanv=', rlam, spanv)
        elif flowtype >= 4:
            boundparam = np.fromfile(fid, dtype=prec, count=4)
            eol = np.fromfile(fid, dtype='i', count=1)
            bstart, blength, rlam, spanv = boundparam
            print('bstart, blength, rlam, spanv =', bstart, blength, rlam, spanv)

        print(f"Re:{Re}, Flowtype:{flowtype} Nx:{storl[0]} Ny:{storl[1]} Nz:{storl[2]}\n")

        # Define parameters
        NNx = storl[0] // 2
        NNy = storl[1]
        NNz = storl[2]
        Re = Re * dstar
        Lx = length[0] / dstar
        Lz = length[1] / dstar
        Ly = 2 / dstar
        t = length[2] / dstar

        # Read velocity field
        if prec == 'f':
            Nx_read = NNx + 1

            def read_component(fid):
                tmp = np.fromfile(fid, dtype=np.float32, count=Nx_read * 2 * NNz * NNy)
                tmp = np.reshape(tmp, (2 * Nx_read, NNy, NNz), order='F')
                tmp = np.delete(tmp, [0, -1], axis=0)  # Remove odd ball
                tmp = tmp.reshape((2, NNx, NNy, NNz), order='F')
                tmp = np.transpose(tmp, (0, 1, 3, 2))
                return tmp[0], tmp[1]
        else:
            Nx_read = NNx + 0.5
            fid.seek(-4, 1)  # Rewind 4 bytes

            def read_component(fid):
                tmp = np.fromfile(fid, dtype=np.float64, count=int(Nx_read * 2 * NNz * NNy))
                tmp = np.reshape(tmp, (int(2 * Nx_read), NNy, NNz), order='F')
                tmp = np.delete(tmp, [0], axis=0)  # Remove odd ball
                tmp = tmp.reshape((2, NNx, NNy, NNz), order='F')
                tmp = np.transpose(tmp, (0, 1, 3, 2))
                return tmp[0], tmp[1]
        print('prec=', prec)
        print(" - Reading p")
        rlu, ilu = read_component(fid)

        fid.close()

    # Scale factor and initial padding
    scale = 1 / dstar
    padx = 0
    padz = 0
    NxF = 2 * NNx
    NzF = NNz

    # Spatial grids in x, z, and y directions
    xF = np.reshape(Lx / NxF * np.arange(-NxF // 2, NxF // 2 + 1), (-1, 1))
    zF = np.reshape(Lz / NzF * np.arange(-NzF // 2, NzF // 2 + 1), (-1, 1))
    yF = np.reshape(scale * (1 + np.cos(np.pi * np.linspace(0, 1, NNy))), (-1, 1))
    xF = -xF[0] + xF

    # Wavenumber vectors
    kxvec = np.linspace(0, 2 * np.pi / Lx * (NNx - 1), NNx)
    kzvec = np.linspace(0, 2 * np.pi / Lz * (NNz // 2 - 1), NNz // 2)
    kzvec = np.concatenate([kzvec, -np.flip(kzvec[0:]) - 1.0])

    xs = Lx / 2.0
    zs = 0.0

    # Precompute cosine and sine terms
    argx = -xs * kxvec
    argx = np.reshape(argx, (-1, 1))
    cx = np.cos(argx)
    sx = np.sin(argx)

    argz = -zs * kzvec
    argz = np.reshape(argz, (1, -1))

    ca = cx * np.cos(argz) - sx * np.sin(argz)
    sa = cx * np.sin(argz) + sx * np.cos(argz)

    ca = np.expand_dims(ca, axis=2)
    sa = np.expand_dims(sa, axis=2)

    def convert_this(rlu, ilu, ca0, sa0):
        hr0 = rlu * ca0 - ilu * sa0
        ilu = ilu * ca0 + rlu * sa0
        rlu = hr0
        return rlu, ilu

    rlu, ilu = convert_this(rlu, ilu, ca, sa)

    # Reshape velocity fields
    p = np.reshape(rlu + (1j * ilu), (NNx, NNz, NNy), order='F')

    # Remove the odd ball
    p = np.concatenate([p[:, :NNz // 2, :], p[:, NNz // 2 + 1:, :]], axis=1)

    return p, xF, yF, zF, Lx, Ly, Lz, t, Re, flowtype, dstar, pou, rlam, spanv


#########################################
def fou2phys(fou, ex=0, ez=0, ncomp=3):
    """
    Perform Fourier transform from Fourier space to physical space.

    Parameters:
    fou: ndarray
        Two-dimensional plane in Fourier space.
    ex: int
        Number of extra zeros in x-direction to improve interpolation.
    ez: int
        Number of extra zeros in z-direction to improve interpolation.
    ncomp: int, optional
        Number of components for Ny division. Default is 3.

    Returns:
    phys: ndarray
        Physical space representation.
    NNx: int
        Extended size in the x-direction.
    NNy: int
        Reduced size in the y-direction based on components.
    NNz: int
        Extended size in the z-direction.
    """

    # Get input array dimensions
    s = fou.shape
    Nx = 2 * s[0]
    Nz = s[1] + 1

    Ny = s[2] if len(s) >= 3 else 1
    Ns = s[3] if len(s) >= 4 else 1
    Nr = s[4] if len(s) >= 5 else 1

    NNx = Nx + ex
    NNy = Ny // ncomp
    NNz = Nz + ez

    if np.ndim(fou) == 3:
        fou = np.expand_dims(fou, axis=(3, 4))

    # Extend the fou array
    test = np.concatenate([
        fou[:, :Nz // 2, :, :, :],
        np.zeros((Nx // 2, 1 + ez, *fou.shape[2:])),
        fou[:, Nz // 2:Nz - 1, :, :, :]
    ], axis=1)

    # Handle flipped conjugate symmetry
    tmp = np.flip(np.flip(test[1:(Nx // 2), 1:(Nz + ez), :, :, :], axis=1), axis=0).conj()
    tmp2 = np.flip(test[1:(Nx // 2), 0, :, :, :], axis=0).conj()
    tmp2 = np.expand_dims(tmp2, axis=1)
    tmp = np.concatenate([tmp2, tmp], axis=1)

    # Add zeros and concatenate for the extended array
    test = np.concatenate([
        test,
        np.zeros((1 + ex, Nz + ez, *test.shape[2:])),
        tmp
    ], axis=0)

    # Perform the inverse FFT and scale
    phys = np.real(np.fft.ifft2(test, axes=[0, 1]) * (Nx + ex) * (Nz + ez))

    return phys, NNx, NNy, NNz


#########################################
def read_from_simson(filename, which_prec='double', IF_read_pressure=False):
    """
    Reads velocity and optionally pressure fields from a binary file in Simson format.
    Only reads *.u and *.u.p fields of the same name

    Parameters:
    filename : str
        Name of the file containing the simulation data.
    which_prec : str
        Precision of the output data ('single' or 'double').
    IF_read_pressure : bool
        If True, reads the pressure field from the corresponding .p file.

    Returns:
    UVW : ndarray
        Velocity field in physical space with shape (NNx, NNy, NNz, 3).
    P : ndarray
        Pressure field in physical space (if IF_read_pressure is True).
    x, y, z : ndarray
        Coordinates of the grid points.
    Re : float
        Reynolds number.
    t : float
        Time.
    """

    # Read velocity field and metadata
    UVW, x, y, z, Lx, Ly, Lz, t, Re, flowtype, dstar, pou, rlam, spanv = readdns(filename)

    # Convert from Fourier to physical space
    UVW, NNx, NNy, NNz = fou2phys(UVW)

    # Handle precision and remove extra points
    if which_prec.lower() == 'single':
        UVW = UVW.astype(np.float32)
        x = x.astype(np.float32)  # Remove extra point at the end for consistency
        z = z.astype(np.float32)
        y = y.astype(np.float32)

    # remove the last element
    x = x[:-1]
    z = z[:-1]

    # Reshape and permute velocity components
    UVW = UVW.reshape((NNx, NNz, NNy, 3), order='F')
    UVW = np.transpose(UVW, (0, 2, 1, 3))  # Reorder to (x, y, z, components)

    # Flip y for [-1, 1] range
    UVW = np.flip(UVW, axis=1)
    y = np.flip(y) - y[0] / 2
    z = z - z[0]  # Shift z to start from 0

    # Initialize pressure as None
    P = None

    # Read pressure field if required
    if IF_read_pressure:
        # from readdns_pSD_v2_conversion import readdns_pSD_v2

        P, _, _, _, _, _, _, _, _, _, _, _, _, _ = readdns_p(f"{filename}.p")
        P, _, _, _ = fou2phys(P)

        if which_prec.lower() == 'single':
            P = P.astype(np.float32)

        P = P.reshape((NNx, NNz, NNy, 1), order='F')
        P = np.transpose(P, (0, 2, 1, 3))  # Reorder to (x, y, z, 1)
        P = np.flip(P, axis=1)

    return UVW, P, x, y, z, Re, t
