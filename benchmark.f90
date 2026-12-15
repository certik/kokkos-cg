program benchmark
    use cg_solver
    use iso_fortran_env, only: int64
    implicit none
    character(256) :: path, variant, arg
    integer :: n, nnz, i, j, k, rep, repeats, iterations
    integer(int64) :: t0, t1, rate
    integer, allocatable :: row(:), col(:), id(:), starts(:), columns(:)
    real(dp), allocatable :: values(:), diag(:), rhs(:), inverse(:)
    integer, allocatable :: position(:), diagonal_index(:)
    integer :: blocks, packed, nv
    integer(int16), allocatable :: offset(:)
    real(dp), allocatable :: a(:), b(:), exact(:), inv(:), x(:), r(:), p(:), ap(:)
    real(dp) :: residual, s, err, norm, true_res, rel_err
    logical :: plain, jacobi, compressed, split, sell, symmetric, edges

    call get_command_argument(1, path)
    call get_command_argument(2, variant)
    call get_command_argument(3, arg)
    read(arg,*) repeats
    call get_command_argument(4, arg)
    sell = arg == "sell"
    edges = arg == "edges"
    symmetric = arg == "symmetric" .or. edges
    if (.not. (sell .or. symmetric .or. arg == "" .or. arg == "csr")) error stop "invalid layout"
    if (repeats < 1) error stop "invalid repeats"
    plain = variant == "plain"
    jacobi = variant == "jacobi" .or. variant == "hybrid"
    compressed = variant == "delta" .or. variant == "split"
    split = plain .or. variant == "split" .or. variant == "hybrid"
    if (.not. (plain .or. jacobi .or. compressed .or. variant == "fused")) error stop "invalid variant"

    open(10,file=trim(path),status="old",action="read",access="stream",form="unformatted")
    read(10) n, nnz
    ! Pad the final slice with inert rows so all lane loops have fixed bounds.
    nv = n
    if (sell .and. n > huge(n)-height+1) error stop "padded vector too large"
    if (sell) nv = ((n-1)/height+1)*height
    allocate(row(n+1), col(nnz), a(nnz), b(nv), exact(n), offset(nnz))
    read(10) row, col, a, b(:n), exact
    close(10)
    allocate(x(nv),r(nv),p(nv),ap(nv),inv(nv),id(nv),position(nv),diagonal_index(n))
    row = row + 1
    col = col + 1
    if (row(1) /= 1 .or. row(n+1) /= nnz+1) error stop "invalid CSR"
    do i = 1, nv
        id(i) = i
        position(i) = i
    end do
    do i = 1, n
        inv(i) = 0
        if (row(i+1) <= row(i) .or. row(i+1) > nnz+1) error stop "invalid row"
        do k = row(i), row(i+1)-1
            j = col(k)
            if (j < 1 .or. j > n) error stop "invalid column"
            if (symmetric .and. k > row(i)) then
                if (j <= col(k-1)) error stop "symmetric layout needs sorted, unique columns"
            end if
            if (j == i) then
                inv(i) = 1.0_dp/a(k)
                diagonal_index(i) = k
            end if
            if (compressed) then
                if (j-i < -32768 .or. j-i > 32767) error stop "offset exceeds int16"
                offset(k) = int(j-i,int16)
            end if
        end do
        if (inv(i) <= 0) error stop "invalid diagonal"
    end do

    if (sell) call pack_slices()
    if (symmetric) call pack_tiles()
    if (edges) call flatten_tiles()
    call system_clock(count_rate=rate)
    do rep = 0, repeats
        call system_clock(t0)
        if (sell .or. symmetric) then
            call solve(nv,packed,blocks,starts,columns,offset,values,diag,rhs,inverse,x,r,p,ap, &
                       plain,jacobi,split,compressed,sell,symmetric,edges,iterations,residual)
        else
            call solve(n,nnz,n,row,col,offset,a,inv,b,inv,x,r,p,ap, &
                       plain,jacobi,split,compressed,sell,symmetric,edges,iterations,residual)
        end if
        call system_clock(t1)
        if (rep == 0) cycle
        ! Verify every timed solution outside the measured interval.
        err = 0
        norm = 0
        do i = 1, n
            r(i) = x(position(i))
        end do
        do i = 1, n
            s = 0
            do k = row(i), row(i+1)-1
                s = s + a(k)*r(col(k))
            end do
            err = err + (b(i)-s)**2
            norm = norm + b(i)**2
        end do
        true_res = sqrt(err/norm)
        rel_err = sqrt(sum((r(:n)-exact)**2)/sum(exact**2))
        if (.not. (true_res <= tol .and. rel_err <= 1.e-3_dp)) error stop "verification failed"
        print *, n, nnz, iterations, real(t1-t0,dp)/real(rate,dp), residual, true_res, rel_err
    end do
contains
    subroutine pack_tiles()
        integer :: u, v, first, src, other, part
        logical :: inside, found
        if (n > (huge(n)-1)/2) error stop "too many rows for tile pointers"
        blocks = 2*n
        allocate(starts(blocks+1),columns(nnz),values(nnz),diag(n),rhs(n),inverse(n))
        rhs = b
        inverse = inv
        packed = 0
        do u = 1, n
            first = ((u-1)/tile)*tile
            diag(u) = a(diagonal_index(u))
            ! Two consecutive segments per row: upper triangle inside the
            ! tile, then all links to other tiles, in either direction.
            do part = 1, 2
                starts(2*u-2+part) = packed+1
                do src = row(u), row(u+1)-1
                    v = col(src)
                    if (v == u) cycle
                    inside = v > first .and. v <= first+tile
                    if (inside .neqv. (part == 1)) cycle
                    found = .false.
                    do other = row(v), row(v+1)-1
                        if (col(other) /= u) cycle
                        if (a(other) /= a(src)) error stop "matrix is not symmetric"
                        found = .true.
                        exit
                    end do
                    if (.not. found) error stop "missing transpose entry"
                    if (inside .and. v < u) cycle
                    packed = packed+1
                    columns(packed) = v
                    values(packed) = a(src)
                    if (compressed) offset(packed) = int(v-u,int16)
                end do
            end do
        end do
        starts(blocks+1) = packed+1
    end subroutine

    subroutine flatten_tiles()
        integer, parameter :: batch = 512, lanes = 16
        integer :: first, part, u, v, src, dst, block, count, length, slot, base
        integer, allocatable :: endpoints(:), bounds(:)
        real(dp), allocatable :: weights(:)
        if (packed > huge(packed)/2) error stop "too many edge endpoints"
        if (compressed .and. tile > huge(0_int16)) error stop "tile index exceeds int16"
        blocks = 2*((n-1)/tile+1)
        deallocate(offset)
        allocate(bounds(blocks+1),weights(packed),endpoints(2*packed),offset(2*packed))
        bounds(1) = 1
        block = 0
        do first = 0, n-1, tile
            do part = 1, 2
                block = block+1
                length = 0
                do u = first+1, min(n,first+tile)
                    length = length + (starts(2*u-1+part)-starts(2*u-2+part))
                end do
                ! Transpose complete batches to separate updates to the same
                ! endpoint. Leave a partial tail in its original order.
                count = 0
                do u = first+1, min(n,first+tile)
                    do src = starts(2*u-2+part), starts(2*u-1+part)-1
                        v = columns(src)
                        base = (count/batch)*batch
                        slot = mod(count,batch)
                        if (base+batch <= length) slot = mod(slot,batch/lanes)*lanes+slot/(batch/lanes)
                        dst = bounds(block)+base+slot
                        count = count+1
                        weights(dst) = values(src)
                        if (compressed) then
                            offset(2*dst-1) = int(u-first,int16)
                            offset(2*dst) = int(v-u,int16)
                        else
                            endpoints(2*dst-1) = u
                            endpoints(2*dst) = v
                        end if
                    end do
                end do
                bounds(block+1) = bounds(block)+length
            end do
        end do
        if (bounds(blocks+1) /= packed+1) error stop "incorrect edge count"
        call move_alloc(bounds,starts)
        call move_alloc(endpoints,columns)
        call move_alloc(weights,values)
    end subroutine

    subroutine pack_slices()
        integer :: first, last, u, v, key, block, width, lane, pos, src, t, length
        integer(int64) :: total
        ! Apply the same local permutation to rows, columns and vectors.
        do first = 1, n, 512
            last = first + min(n-first,511)
            do u = first+1, last
                key = id(u)
                v = u
                do while (v > first)
                    t = id(v-1)
                    if (row(t+1)-row(t) <= row(key+1)-row(key)) exit
                    id(v) = t
                    v = v-1
                end do
                id(v) = key
            end do
        end do
        do u = 1, n
            position(id(u)) = u
        end do
        if (compressed) then
            ! Fall back to input order if sorting would overflow an offset.
            check_offsets: do u = 1, n
                do src = row(u), row(u+1)-1
                    v = position(col(src))-position(u)
                    if (v < -32768 .or. v > 32767) then
                        do t = 1, n
                            id(t) = t
                            position(t) = t
                        end do
                        exit check_offsets
                    end if
                end do
            end do check_offsets
        end if
        allocate(rhs(nv),inverse(nv),diag(nv))
        rhs = 0
        inverse = 0
        diag = 0
        do u = 1, n
            t = id(u)
            rhs(u) = b(t)
            inverse(u) = inv(t)
            diag(u) = a(diagonal_index(t))
        end do
        blocks = nv/height
        allocate(starts(blocks+1))
        total = 0
        starts(1) = 1
        do block = 1, blocks
            width = 0
            do u = (block-1)*height+1, min(n,block*height)
                t = id(u)
                width = max(width,row(t+1)-row(t)-1)
            end do
            total = total + width
            if (total*height >= huge(packed)) error stop "packed matrix too large"
            starts(block+1) = int(total)+1
        end do
        packed = int(total*height)
        deallocate(offset)
        allocate(columns(packed),values(packed),offset(packed))
        do block = 1, blocks
            first = (block-1)*height
            width = starts(block+1)-starts(block)
            do lane = 1, height
                t = id(first+lane)
                length = 0
                if (t <= n) length = row(t+1)-row(t)-1
                do u = 0, width-1
                    pos = (starts(block)-1+u)*height+lane
                    columns(pos) = first+lane
                    values(pos) = 0
                    if (u < length) then
                        src = row(t)+u
                        if (src >= diagonal_index(t)) src = src+1
                        columns(pos) = position(col(src))
                        values(pos) = a(src)
                    end if
                    if (compressed) offset(pos) = int(columns(pos)-(first+lane),int16)
                end do
            end do
        end do
    end subroutine
end program
