import torch
import geoopt
from typing import List, Tuple


class GeooptProductSphereManifold(geoopt.Manifold):
    """Product of ``num_blocks`` unit spheres (one per latent block), backed by geoopt.

    Points and tangent vectors are centred per block (the zero-mean hyperplane of LayerNorm)
    before projection. Implements the operations used by training and sampling and the
    methods ``geoopt.Manifold`` declares abstract.
    """

    name = "GeooptProductSphere"
    ndim = 1
    reversible = True

    def __init__(self, num_blocks: int, total_dim: int):
        super().__init__()
        if total_dim % num_blocks != 0:
            raise ValueError(
                f"total_dim ({total_dim}) must be divisible by num_blocks ({num_blocks})"
            )
        self.num_blocks = num_blocks
        self.total_dim = total_dim
        self.block_dim = total_dim // num_blocks
        self._spheres = [geoopt.manifolds.Sphere() for _ in range(num_blocks)]

    def _center(self, x: torch.Tensor) -> torch.Tensor:
        return x - x.mean(dim=-1, keepdim=True)

    def _project_block_point(self, sphere, x_block: torch.Tensor) -> torch.Tensor:
        x_centered = self._center(x_block)
        return sphere.projx(x_centered)

    def _project_block_tangent(
        self, sphere, x_block: torch.Tensor, u_block: torch.Tensor
    ) -> torch.Tensor:
        u_centered = self._center(u_block)
        u_tan = sphere.proju(x_block, u_centered)
        # second pass: removes the rounding drift of the first
        return sphere.proju(x_block, self._center(u_tan))

    def _chunk(self, x: torch.Tensor) -> List[torch.Tensor]:
        return list(torch.chunk(x, self.num_blocks, dim=-1))

    def _merge(self, blocks: List[torch.Tensor]) -> torch.Tensor:
        return torch.cat(blocks, dim=-1)

    def _check_point_on_manifold(self, x, *, atol=1e-5, rtol=1e-5):
        return True, None

    def _check_vector_on_tangent(self, x, u, *, atol=1e-5, rtol=1e-5):
        return True, None

    def projx(self, x: torch.Tensor) -> torch.Tensor:
        return self._merge(
            [
                self._project_block_point(s, b)
                for s, b in zip(self._spheres, self._chunk(x))
            ]
        )

    def proju(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        xb = self._chunk(x)
        ub = self._chunk(u)
        return self._merge(
            [
                self._project_block_tangent(
                    s,
                    self._project_block_point(s, xi),
                    ui,
                )
                for s, xi, ui in zip(self._spheres, xb, ub)
            ]
        )

    def egrad2rgrad(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        return self.proju(x, u)

    def expmap(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        xb = self._chunk(x)
        ub = self._chunk(u)
        return self._merge(
            [
                self._project_block_point(
                    s,
                    s.expmap(
                        self._project_block_point(s, xi),
                        self._project_block_tangent(
                            s,
                            self._project_block_point(s, xi),
                            ui,
                        ),
                    ),
                )
                for s, xi, ui in zip(self._spheres, xb, ub)
            ]
        )

    def logmap(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        xb = self._chunk(x)
        yb = self._chunk(y)
        return self._merge(
            [
                self._project_block_tangent(
                    s,
                    xi_proj,
                    s.logmap(xi_proj, yi_proj),
                )
                for s, xi_proj, yi_proj in (
                    (
                        s,
                        self._project_block_point(s, xi),
                        self._project_block_point(s, yi),
                    )
                    for s, xi, yi in zip(self._spheres, xb, yb)
                )
            ]
        )

    def transp(self, x: torch.Tensor, y: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        xb = self._chunk(x)
        yb = self._chunk(y)
        vb = self._chunk(v)

        out_blocks = []
        for s, xi, yi, vi in zip(self._spheres, xb, yb, vb):
            xi_proj = self._project_block_point(s, xi)
            yi_proj = self._project_block_point(s, yi)
            vi_proj = self._project_block_tangent(s, xi_proj, vi)

            # Parallel transport along the geodesic from x to y:
            #   v - <v, y> / (1 + <x, y>) * (x + y); the clamp guards antipodal points.
            xy_inner = (xi_proj * yi_proj).sum(dim=-1, keepdim=True)
            vy_inner = (vi_proj * yi_proj).sum(dim=-1, keepdim=True)
            denom = torch.clamp(1.0 + xy_inner, min=1e-6)
            vi_transp = vi_proj - (vy_inner / denom) * (xi_proj + yi_proj)

            out_blocks.append(self._project_block_tangent(s, yi_proj, vi_transp))

        return self._merge(out_blocks)

    def inner(
        self,
        x: torch.Tensor,
        u: torch.Tensor,
        v: torch.Tensor = None,
        *,
        keepdim: bool = False,
    ) -> torch.Tensor:
        if v is None:
            v = u
        xb = self._chunk(x)
        ub = self._chunk(u)
        vb = self._chunk(v)
        out = [
            s.inner(
                xi_proj,
                self._project_block_tangent(s, xi_proj, ui),
                self._project_block_tangent(s, xi_proj, vi),
                keepdim=keepdim,
            )
            for s, xi_proj, ui, vi in (
                (s, self._project_block_point(s, xi), ui, vi)
                for s, xi, ui, vi in zip(self._spheres, xb, ub, vb)
            )
        ]
        return torch.stack(out, dim=0).sum(dim=0)

    def retr(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        return self.projx(x + u)

    def geodesic(
        self, x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        if t.ndim == 1:
            t = t.view(-1, 1, 1)
        elif t.ndim == 2:
            t = t.unsqueeze(1)
        shooting = self.logmap(x0, x1)
        return self.expmap(x0, t * shooting)

    def cond_u(
        self, x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x_t = self.geodesic(x0, x1, t)
        shoot = self.logmap(x0, x1)
        u_t = self.transp(x0, x_t, shoot)
        return x_t, u_t

    @torch.no_grad()
    def solve_path(self, odefunc, x0: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Riemannian Euler along the time grid ``t``: x <- Exp_x(dt * Pi_x(v(t, x))), followed
        by a projection onto the manifold. Returns the final state."""
        xt = x0
        for i in range(t.shape[0] - 1):
            t0, dt = t[i], t[i + 1] - t[i]
            vt = self.proju(xt, odefunc(t0, xt))
            xt = self.projx(self.expmap(xt, dt * vt))
        return xt
