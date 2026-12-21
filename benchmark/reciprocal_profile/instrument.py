"""Create a private include overlay; production headers remain untouched."""
from pathlib import Path
import argparse
parser = argparse.ArgumentParser()
parser.add_argument('destination', type=Path)
parser.add_argument('--interpolation-bytes', type=int, default=64)
parser.add_argument('--no-gather-autovec', action='store_true')
args = parser.parse_args()
root = Path(__file__).resolve().parents[2]
relative = Path('libewald/ewald/evaluation/plan.hpp')
source = (root / 'include' / relative).read_text()
# Match only evaluate_into's PME block, not assign_source_spectrum.
start = source.index('    void evaluate_into(')
prefix, body = source[:start], source[start:]
statements = {
    'assignment': '''state_->kernels[0]->scatter(g,
                                                positions,
                                                sources,
                                                SpatialView<Real>(input.view().data(),
                                                                  grid_,
                                                                  mesh_->forward.batch_size(),
                                                                  mesh_->transform()),
                                                e);''',
    'forward_fft': 'mesh_->forward.execute(input, work.fft->fft_scratch(), e);',
    'modes': '''for (std::size_t i = 0; i < field_count(); ++i)
                        state_->kernels[i]->modes(g, input.view(), slice(i), e);''',
    'inverse_fft': 'mesh_->backward.execute(output, work.fft->fft_scratch(), e);',
    'interpolation': '''for (std::size_t i = 0; i < field_count(); ++i)
                        state_->kernels[i]->gather(
                            g,
                            positions,
                            outputs[i].field,
                            SpatialView<Real>(slice(i).data(),
                                              grid_,
                                              state_->kernels[i]->result_components(),
                                              mesh_->transform()),
                            write,
                            e);''',
}
for phase, statement in statements.items():
    assert body.count(statement) == 1, (phase, 'source changed; update instrumentation')
    body = body.replace(statement,
        f'::pme_profile::measure(::pme_profile::Phase::{phase}, [&] {{ {statement} }});')
target = args.destination / relative
target.parent.mkdir(parents=True, exist_ok=True)
timer = Path(__file__).resolve().with_name('phase_timer.hpp')
target.write_text(f'#include "{timer}"\n' + prefix + body)
# Vary only the interpolation tag. Kernel/FFT compile targets remain identical.
relative = Path('libewald/ewald/mesh/simd/interpolation.hpp')
source = (root / 'include' / relative).read_text()
assert source.count('64 / sizeof(Real)') == 4
source = source.replace('64 / sizeof(Real)', f'{args.interpolation_bytes} / sizeof(Real)')
target = args.destination / relative
target.parent.mkdir(parents=True, exist_ok=True)
target.write_text(source)

if args.no_gather_autovec:
    relative = Path('libewald/ewald/mesh/interpolation.hpp')
    source = (root / 'include' / relative).read_text()
    marker = 'LIBEWALD_HOST_DEVICE void gather_particle('
    assert source.count(marker) == 1
    source = source.replace(marker,
        '__attribute__((optimize("no-tree-loop-vectorize", "no-tree-slp-vectorize")))\n' + marker)
    target = args.destination / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source)
