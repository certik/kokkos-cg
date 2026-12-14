module cg_solver
    use iso_fortran_env, only: real64, int16
    implicit none
    integer, parameter :: dp = real64
    real(dp), parameter :: tol = 1.e-8_dp
contains
    subroutine solve(n, nnz, row, col, offset, a, b, inv, x, r, z, p, ap, &
                     plain, jacobi, split, compressed, iterations, residual)
        integer, intent(in) :: n, nnz, row(n+1), col(nnz)
        integer(int16), intent(in) :: offset(nnz)
        real(dp), intent(in) :: a(nnz), b(n), inv(n)
        real(dp), intent(out) :: x(n), r(n), z(n), p(n), ap(n), residual
        logical, intent(in) :: plain, jacobi, split, compressed
        integer, intent(out) :: iterations
        integer :: i, k, j
        real(dp) :: b2, rr, rho, next_rho, pap, alpha, beta, s

        b2 = 0
        rho = 0
        if (jacobi) then
            do concurrent (i=1:n) reduce(+:b2,rho)
                x(i) = 0
                r(i) = b(i)
                z(i) = inv(i)*b(i)
                p(i) = z(i)
                b2 = b2 + b(i)*b(i)
                rho = rho + b(i)*z(i)
            end do
        else
            do concurrent (i=1:n) reduce(+:b2)
                x(i) = 0
                r(i) = b(i)
                p(i) = b(i)
                b2 = b2 + b(i)*b(i)
            end do
            rho = b2
        end if
        if (b2 == 0) then
            residual = 0
            iterations = 0
            return
        end if

        do iterations = 1, 4000
            pap = 0
            if (split) then
                do concurrent (i=1:n) local(k,j,s)
                    s = 0
                    do k = row(i), row(i+1)-1
                        if (compressed) then
                            j = i + offset(k)
                        else
                            j = col(k)
                        end if
                        s = s + a(k)*p(j)
                    end do
                    ap(i) = s
                end do
                do concurrent (i=1:n) reduce(+:pap)
                    pap = pap + p(i)*ap(i)
                end do
            else
                do concurrent (i=1:n) local(k,j,s) reduce(+:pap)
                    s = 0
                    do k = row(i), row(i+1)-1
                        if (compressed) then
                            j = i + offset(k)
                        else
                            j = col(k)
                        end if
                        s = s + a(k)*p(j)
                    end do
                    ap(i) = s
                    pap = pap + p(i)*s
                end do
            end if
            if (.not. (pap > 0)) error stop "CG breakdown"
            alpha = rho/pap
            rr = 0
            next_rho = 0
            if (jacobi) then
                do concurrent (i=1:n) reduce(+:rr,next_rho)
                    x(i) = x(i) + alpha*p(i)
                    r(i) = r(i) - alpha*ap(i)
                    z(i) = inv(i)*r(i)
                    rr = rr + r(i)*r(i)
                    next_rho = next_rho + r(i)*z(i)
                end do
            else if (plain) then
                do concurrent (i=1:n)
                    x(i) = x(i) + alpha*p(i)
                end do
                do concurrent (i=1:n)
                    r(i) = r(i) - alpha*ap(i)
                end do
                do concurrent (i=1:n) reduce(+:rr)
                    rr = rr + r(i)*r(i)
                end do
                next_rho = rr
            else
                do concurrent (i=1:n) reduce(+:rr)
                    x(i) = x(i) + alpha*p(i)
                    r(i) = r(i) - alpha*ap(i)
                    rr = rr + r(i)*r(i)
                end do
                next_rho = rr
            end if
            if (rr <= tol*tol*b2) then
                residual = sqrt(rr/b2)
                return
            end if
            if (.not. (next_rho > 0)) error stop "invalid residual"
            beta = next_rho/rho
            if (jacobi) then
                do concurrent (i=1:n)
                    p(i) = z(i) + beta*p(i)
                end do
            else
                do concurrent (i=1:n)
                    p(i) = r(i) + beta*p(i)
                end do
            end if
            rho = next_rho
        end do
        error stop "CG did not converge"
    end subroutine
end module
