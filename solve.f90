module cg_solver
    use iso_fortran_env, only: real64, int16
    implicit none
    integer, parameter :: dp = real64, height = 16, tile = 16384
    real(dp), parameter :: tol = 1.e-8_dp
contains
    subroutine solve(n, nnz, blocks, row, col, offset, a, diag, b, inv, x, r, p, ap, &
                     plain, jacobi, split, compressed, sell, symmetric, edges, iterations, residual)
        logical, intent(in) :: plain, jacobi, split, compressed, sell, symmetric, edges
        integer, intent(in) :: n, nnz, blocks, row(blocks+1)
        integer, intent(in) :: col(nnz*merge(2,1,edges))
        integer(int16), intent(in) :: offset(nnz*merge(2,1,edges))
        real(dp), intent(in) :: a(nnz), diag(n), b(n), inv(n)
        real(dp), intent(out) :: x(n), r(n), p(n), ap(n), residual
        integer, intent(out) :: iterations
        integer :: i, k, j, ib, lane, first
        real(dp) :: sums(height)
        real(dp) :: b2, rr, rho, next_rho, pap, alpha, beta, s

        b2 = 0
        rho = 0
        if (jacobi) then
            do concurrent (i=1:n) reduce(+:b2,rho)
                x(i) = 0
                r(i) = b(i)
                p(i) = inv(i)*b(i)
                b2 = b2 + b(i)*b(i)
                rho = rho + b(i)*p(i)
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
            if (edges) then
                do concurrent (ib=1:(n-1)/tile+1) local(first,i,k,j) reduce(+:pap)
                    first = (ib-1)*tile
                    do i = first+1, min(n,first+tile)
                        ap(i) = diag(i)*p(i)
                    end do
                    ! Internal edges update both endpoints; boundary edges
                    ! only update the one owned by this tile.
                    do k = row(2*ib-1), row(2*ib)-1
                        if (compressed) then
                            i = first + offset(2*k-1)
                            j = i + offset(2*k)
                        else
                            i = col(2*k-1)
                            j = col(2*k)
                        end if
                        ap(i) = ap(i) + a(k)*p(j)
                        ap(j) = ap(j) + a(k)*p(i)
                    end do
                    do k = row(2*ib), row(2*ib+1)-1
                        if (compressed) then
                            i = first + offset(2*k-1)
                            j = i + offset(2*k)
                        else
                            i = col(2*k-1)
                            j = col(2*k)
                        end if
                        ap(i) = ap(i) + a(k)*p(j)
                    end do
                    if (.not. split) then
                        do i = first+1, min(n,first+tile)
                            pap = pap + ap(i)*p(i)
                        end do
                    end if
                end do
            else if (symmetric) then
                ! Each tile owns its output rows. Only edges inside the tile
                ! update both endpoints; boundary edges are ordinary gathers.
                do concurrent (ib=1:(n-1)/tile+1) local(first,i,k,j,s) reduce(+:pap)
                    first = (ib-1)*tile
                    do i = first+1, min(n,first+tile)
                        ap(i) = diag(i)*p(i)
                    end do
                    do i = first+1, min(n,first+tile)
                        s = ap(i)
                        do k = row(2*i-1), row(2*i)-1
                            if (compressed) then
                                j = i + offset(k)
                            else
                                j = col(k)
                            end if
                            s = s + a(k)*p(j)
                            ap(j) = ap(j) + a(k)*p(i)
                        end do
                        do k = row(2*i), row(2*i+1)-1
                            if (compressed) then
                                j = i + offset(k)
                            else
                                j = col(k)
                            end if
                            s = s + a(k)*p(j)
                        end do
                        ap(i) = s
                        if (.not. split) pap = pap + s*p(i)
                    end do
                end do
            else if (sell) then
                do concurrent (ib=1:blocks) local(first,sums,lane,k,j) reduce(+:pap)
                    first = (ib-1)*height
                    do lane = 1, height
                        sums(lane) = diag(first+lane)*p(first+lane)
                    end do
                    if (compressed) then
                        do k = row(ib), row(ib+1)-1
                            do lane = 1, height
                                j = first + lane + offset((k-1)*height+lane)
                                sums(lane) = sums(lane) + a((k-1)*height+lane)*p(j)
                            end do
                        end do
                    else
                        do k = row(ib), row(ib+1)-1
                            do lane = 1, height
                                j = col((k-1)*height+lane)
                                sums(lane) = sums(lane) + a((k-1)*height+lane)*p(j)
                            end do
                        end do
                    end if
                    do lane = 1, height
                        ap(first+lane) = sums(lane)
                    end do
                    if (.not. split) then
                        do lane = 1, height
                            pap = pap + p(first+lane)*sums(lane)
                        end do
                    end if
                end do
            else if (split) then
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
            if (split) then
                do concurrent (i=1:n) reduce(+:pap)
                    pap = pap + p(i)*ap(i)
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
                    ! The product is dead after updating r; reuse its slot for z.
                    ap(i) = inv(i)*r(i)
                    rr = rr + r(i)*r(i)
                    next_rho = next_rho + r(i)*ap(i)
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
                    p(i) = ap(i) + beta*p(i)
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
