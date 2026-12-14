program benchmark
    use cg_solver
    use iso_fortran_env, only: int64
    implicit none
    character(256) :: path, variant, arg
    integer :: n, nnz, i, j, k, rep, repeats, iterations
    integer(int64) :: t0, t1, rate
    integer, allocatable :: row(:), col(:)
    integer(int16), allocatable :: offset(:)
    real(dp), allocatable :: a(:), b(:), exact(:), inv(:), x(:), r(:), p(:), ap(:), z(:)
    real(dp) :: residual, s, err, norm, true_res, rel_err
    logical :: plain, jacobi, compressed, split

    call get_command_argument(1, path)
    call get_command_argument(2, variant)
    call get_command_argument(3, arg)
    read(arg,*) repeats
    if (repeats < 1) error stop "invalid repeats"
    plain = variant == "plain"
    jacobi = variant == "jacobi" .or. variant == "hybrid"
    compressed = variant == "delta" .or. variant == "split"
    split = plain .or. variant == "split" .or. variant == "hybrid"
    if (.not. (plain .or. jacobi .or. compressed .or. variant == "fused")) error stop "invalid variant"

    open(10,file=trim(path),status="old",action="read",access="stream",form="unformatted")
    read(10) n, nnz
    allocate(row(n+1), col(nnz), a(nnz), b(n), exact(n), offset(nnz))
    read(10) row, col, a, b, exact
    close(10)
    allocate(x(n),r(n),p(n),z(n),ap(n),inv(n))
    row = row + 1
    col = col + 1
    if (row(1) /= 1 .or. row(n+1) /= nnz+1) error stop "invalid CSR"
    do i = 1, n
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

    call system_clock(count_rate=rate)
    do rep = 0, repeats
        call system_clock(t0)
        call solve(n,nnz,row,col,offset,a,b,inv,x,r,z,p,ap,plain,jacobi,split,compressed,iterations,residual)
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
        rel_err = sqrt(sum((x-exact)**2)/sum(exact**2))
        if (.not. (true_res <= tol .and. rel_err <= 1.e-3_dp)) error stop "verification failed"
        print *, n, nnz, iterations, real(t1-t0,dp)/real(rate,dp), residual, true_res, rel_err
    end do
end program
