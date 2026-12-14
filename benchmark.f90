program benchmark
    use cg_solver
    use iso_fortran_env, only: int64
    implicit none
    character(256) :: path, variant, arg
    integer :: n, nnz, i, j, k, rep, repeats, iterations
    integer(int64) :: t0, t1, rate
    integer, allocatable :: row(:), col(:), id(:), starts(:), columns(:)
    real(dp), allocatable :: values(:)
    integer :: blocks, packed, nv
    integer(int16), allocatable :: offset(:)
    real(dp), allocatable :: a(:), b(:), exact(:), inv(:), x(:), r(:), p(:), ap(:)
    real(dp) :: residual, s, err, norm, true_res, rel_err
    logical :: plain, jacobi, compressed, split, sell, ordered

    call get_command_argument(1, path)
    call get_command_argument(2, variant)
    call get_command_argument(3, arg)
    read(arg,*) repeats
    call get_command_argument(4, arg)
    sell = arg == "sell"
    if (.not. sell .and. arg /= "" .and. arg /= "csr") error stop "invalid layout"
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
    allocate(x(nv),r(nv),p(nv),ap(nv),inv(nv),id(nv))
    do i = n+1, nv
        b(i) = 0
        inv(i) = 1
        id(i) = i
    end do
    row = row + 1
    col = col + 1
    if (row(1) /= 1 .or. row(n+1) /= nnz+1) error stop "invalid CSR"
    do i = 1, n
        id(i) = i
        inv(i) = 0
        if (row(i+1) <= row(i) .or. row(i+1) > nnz+1) error stop "invalid row"
        do k = row(i), row(i+1)-1
            j = col(k)
            if (j < 1 .or. j > n) error stop "invalid column"
            if (j == i) inv(i) = 1.0_dp/a(k)
            if (compressed) then
                if (j-i < -32768 .or. j-i > 32767) error stop "offset exceeds int16"
                offset(k) = int(j-i,int16)
            end if
        end do
        if (inv(i) <= 0) error stop "invalid diagonal"
    end do

    ordered = .true.
    if (sell) call pack_slices()
    call system_clock(count_rate=rate)
    do rep = 0, repeats
        call system_clock(t0)
        if (sell) then
            call solve(nv,packed,blocks,starts,columns,offset,values,id,b,inv,x,r,p,ap, &
                       plain,jacobi,split,compressed,sell,ordered,iterations,residual)
        else
            call solve(n,nnz,n,row,col,offset,a,id,b,inv,x,r,p,ap, &
                       plain,jacobi,split,compressed,sell,ordered,iterations,residual)
        end if
        call system_clock(t1)
        if (rep == 0) cycle
        ! Verify every timed solution outside the measured interval.
        err = 0
        norm = 0
        do i = 1, n
            s = 0
            do k = row(i), row(i+1)-1
                s = s + a(k)*x(col(k))
            end do
            err = err + (b(i)-s)**2
            norm = norm + b(i)**2
        end do
        true_res = sqrt(err/norm)
        rel_err = sqrt(sum((x(:n)-exact)**2)/sum(exact**2))
        if (.not. (true_res <= tol .and. rel_err <= 1.e-3_dp)) error stop "verification failed"
        print *, n, nnz, iterations, real(t1-t0,dp)/real(rate,dp), residual, true_res, rel_err
    end do
contains
    subroutine pack_slices()
        integer :: first, last, u, v, key, block, width, lane, pos, src, t, length
        integer(int64) :: total
        ! Stable local scheduling only: the vectors retain their original indices.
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
                    ordered = .false.
                end do
                id(v) = key
            end do
        end do
        ! Row lengths increase within each window, which contains whole slices.
        blocks = nv/height
        allocate(starts(blocks+1))
        total = 0
        starts(1) = 1
        do block = 1, blocks
            t = id(min(n,block*height))
            total = total + row(t+1)-row(t)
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
                if (t <= n) length = row(t+1)-row(t)
                do u = 0, width-1
                    pos = (starts(block)-1+u)*height+lane
                    columns(pos) = t
                    values(pos) = 0
                    if (u < length) then
                        src = row(t)+u
                        columns(pos) = col(src)
                        values(pos) = a(src)
                    end if
                    if (compressed) offset(pos) = int(columns(pos)-t,int16)
                end do
            end do
        end do
    end subroutine
end program
