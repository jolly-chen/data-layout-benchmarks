// Tests of the Cell plugin: the input parser reads the Cell dataset in
// tests/data, and the stencil kernel gives the same results on every generated
// Cell layout as on a plain std::vector<Cell>.

#include "cell_kernels.h"
#include "layout_helpers.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <string>
#include <vector>

#ifndef TEST_DATA_DIR
#error "TEST_DATA_DIR must be defined"
#endif

namespace {

constexpr size_t alignment = 64;
constexpr size_t n = 1000;

const Datasets &CellData() {
  static const Datasets d = [] {
    Datasets d;
    d.SetListFile("Cell", TEST_DATA_DIR "/cell_inputs");
    d.Reserve<Cell>(n, 1);
    d.Load();
    return d;
  }();
  return d;
}

} // namespace

// cells.csv has only some members, in another order than in cell.spec
TEST(Cell, ReadCsv) {
  const auto &cells = CellData().Get<Cell>()[0];
  ASSERT_GT(cells.size(), 3u);
  EXPECT_EQ(cells[3].material, 3);
  EXPECT_EQ(cells[3].density, 2.5f);
  EXPECT_EQ(cells[3].x, 1.5);
  EXPECT_EQ(cells[3].y, 0);
  EXPECT_EQ(cells[3].z, 0);
}

TEST(Cell, StencilOnEveryLayout) {
  const Datasets &d = CellData();
  // Reference: the kernel on a plain vector, which has the same interface
  std::vector<double> reference(n);
  kernels::Stencil(d.Get<Cell>()[0], reference);

  size_t layouts = 0;
  ForEachLayout<Cell>([&]<class C>() {
    ++layouts;
    plugin::StencilOnCell::Setup<C> s(n, alignment, d);
    plugin::StencilOnCell::run(s);
    auto out = plugin::StencilOnCell::output(s);
    EXPECT_TRUE(std::ranges::equal(out, reference)) << C::to_string() << ": results differ from the reference";
  });
  EXPECT_GT(layouts, 2u) << "too few Cell layouts found";
}

// The Particle layouts generated next to the Cell layouts are not Cell layouts
TEST(Cell, ParticleLayoutsAreSeparate) {
  size_t particle_layouts = 0;
  ForEachLayout<Particle>([&]<class C>() { ++particle_layouts; });
  EXPECT_EQ(particle_layouts, 2u) << "expected only AoS and SoA";
}
