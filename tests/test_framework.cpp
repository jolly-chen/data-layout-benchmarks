// Tests of the framework on the Particle layouts generated for the tests:
// - the driver finds every generated layout, and only layouts of the right struct,
// - problem sizes are the largest that fit the byte targets,
// - the input parser maps CSV columns to members and rejects malformed datasets,
// - every kernel gives the reference results (generated with ROOT) on every layout.
// Reads its datasets from tests/data (TEST_DATA_DIR).

#include "benchmarks.h"
#include "datasets.h"
#include "layout_helpers.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cmath>
#include <fstream>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#ifndef TEST_DATA_DIR
#error "TEST_DATA_DIR must be defined"
#endif

namespace {

const std::string data_dir = TEST_DATA_DIR;
constexpr size_t alignment = 64;

/* Read reference values in the validation file. */
std::vector<double> ReadReference(const std::string &path) {
  std::vector<double> values;
  std::ifstream is(path);
  for (std::string line; std::getline(is, line);) {
    values.push_back(std::stod(line));
  }
  return values;
}

/* Path of a dataset in tests/data/parser, made to test the input parser. */
std::string ParserData(const std::string &name) { return data_dir + "/parser/" + name; }

/* Matches a callable that throws a std::runtime_error whose message contains text. */
auto ThrowsWith(const std::string &text) {
  return testing::ThrowsMessage<std::runtime_error>(testing::HasSubstr(text));
}

/* The two Particle datasets in tests/particle_inputs, 1000 rows each. Loaded
 * once, on first use, and shared by the tests that only read them. */
const Datasets &ParticleData() {
  static const Datasets d = [] {
    Datasets d;
    d.SetDefaultListFile(data_dir + "/particle_inputs");
    d.Reserve<Particle>(1000, 2);
    d.Load();
    return d;
  }();
  return d;
}

/* Run K on every layout with n elements and compare its output with reference. */
template <class K>
void CheckKernel(const std::vector<double> &reference, size_t n) {
  SCOPED_TRACE("n=" + std::to_string(n));
  const Datasets &d = ParticleData();
  ForEachLayout<Particle>([&]<class C>() {
    SCOPED_TRACE(C::to_string());
    typename K::template Setup<C> s(n, alignment, d);
    K::run(s);
    auto out = K::output(s);

    if constexpr (K::validate_prefix) {
      EXPECT_EQ(out.size(), n);
      EXPECT_LE(n, reference.size());
    } else {
      EXPECT_EQ(out.size(), reference.size());
    }
    // Counted rather than asserted per element, so that a wrong layout
    // reports one failure instead of one per result.
    size_t mismatches = 0;
    for (size_t i = 0; i < out.size() && i < reference.size(); ++i) {
      mismatches += !(std::abs(out[i] - reference[i]) <= 1e-6);
    }
    EXPECT_EQ(mismatches, 0u) << "of " << out.size() << " results differ from the reference";
  });
}

} // namespace

TEST(Layouts, Enumeration) {
  std::set<std::string> names;
  size_t count = 0;
  ForEachLayout<Particle>([&]<class C>() {
    ++count;
    names.insert(C::to_string());
  });
  // tests/CMakeLists.txt generates every 1000th layout plus AoS and SoA. The
  // names come from generated containers, so the right number of distinct
  // names means all of them were found.
  constexpr size_t expected_layouts = 39;
  EXPECT_EQ(count, expected_layouts);
  EXPECT_EQ(names.size(), count) << "layout names are not distinct";
  EXPECT_TRUE(names.contains("PartitionedContainer0123456")) << "AoS layout missing";
  EXPECT_TRUE(names.contains("PartitionedContainer0_1_2_3_4_5_6")) << "SoA layout missing";
}

template <class K>
class ProblemSize : public testing::Test {};
using ParticleKernels = testing::Types<bench::InvariantMassSequential, bench::InvariantMassRandom>;
TYPED_TEST_SUITE(ProblemSize, ParticleKernels);

TYPED_TEST(ProblemSize, LargestThatFitsTarget) {
  using K = TypeParam;
  for (size_t target : {size_t{32768}, size_t{33554432}}) {
    SCOPED_TRACE("target " + std::to_string(target));
    // The problem size is common for all layouts and is as close as possible
    // to the target byte size, but never larger.
    const size_t n = bench::ProblemSize<K>(target, alignment);
    bool next_too_large = false;
    ForEachLayout<Particle>([&]<class C>() {
      EXPECT_LE(K::template bytes_for_all<C>(n, alignment), target) << C::to_string() << " with n=" << n;
      next_too_large |= K::template bytes_for_all<C>(n + 1, alignment) > target;
    });
    EXPECT_GT(n, 0u);
    EXPECT_TRUE(next_too_large) << "n=" << n << " is not the largest that fits every layout";
  }
}

TEST(ReadCsv, ColumnsInAnyOrder) {
  auto data = ReadCsv<Particle>(ParserData("reordered.csv"), 1);
  ASSERT_EQ(data.size(), 1u);
  EXPECT_EQ(data[0].pt, 5);
  EXPECT_EQ(data[0].eta, 6);
  EXPECT_EQ(data[0].phi, 7);
  EXPECT_EQ(data[0].e, 8);
}

TEST(ReadCsv, MembersWithoutColumnAreZero) {
  auto data = ReadCsv<Particle>(ParserData("reordered.csv"), 1);
  ASSERT_EQ(data.size(), 1u);
  EXPECT_EQ(data[0].id, 0);
  EXPECT_EQ(data[0].charge, 0);
  EXPECT_EQ(data[0].posCovMatrix[0][0], 0);
  EXPECT_EQ(data[0].posCovMatrix[0][1], 0);
  EXPECT_EQ(data[0].posCovMatrix[0][2], 0);
  EXPECT_EQ(data[0].posCovMatrix[1][0], 0);
  EXPECT_EQ(data[0].posCovMatrix[1][1], 0);
  EXPECT_EQ(data[0].posCovMatrix[1][2], 0);
  EXPECT_EQ(data[0].posCovMatrix[2][0], 0);
  EXPECT_EQ(data[0].posCovMatrix[2][1], 0);
  EXPECT_EQ(data[0].posCovMatrix[2][2], 0);
}

// Arithmetic members of other types, and whitespace around values
TEST(ReadCsv, OtherTypesAndWhitespace) {
  auto data = ReadCsv<Particle>(ParserData("types.csv"), 1);
  ASSERT_EQ(data.size(), 1u);
  EXPECT_EQ(data[0].id, -3);
  EXPECT_EQ(data[0].charge, 1);
  EXPECT_EQ(data[0].pt, 2.5);
}

TEST(ReadCsv, RejectsMalformedDatasets) {
  // dataset in tests/data/parser, rows to read, expected part of the error message
  const std::vector<std::tuple<std::string, size_t, std::string>> cases = {
      {"no_header.csv", 1, "header row"},       {"unknown.csv", 1, "'mass'"},
      {"array.csv", 1, "non-arithmetic"},       {"twice.csv", 1, "twice"},
      {"short.csv", 2, "Not enough data"},      {"bad_value.csv", 1, "not a valid value"},
      {"bad_row.csv", 1, "has 1 values"},
  };
  for (const auto &[file, rows, text] : cases) {
    EXPECT_THAT([&] { ReadCsv<Particle>(ParserData(file), rows); }, ThrowsWith(text)) << file;
  }
}

TEST(Datasets, KeepsLargestReservation) {
  Datasets d;
  d.SetDefaultListFile(data_dir + "/particle_inputs");
  d.Reserve<Particle>(10, 2);
  d.Reserve<Particle>(1000, 1); // the largest number of rows and files is kept
  d.Load();
  const auto &p = d.Get<Particle>();
  ASSERT_EQ(p.size(), 2u);
  EXPECT_EQ(p[0].size(), 1000u);
  EXPECT_EQ(p[1].size(), 1000u);
}

TEST(Datasets, RejectsTooFewDatasets) {
  Datasets d;
  d.SetListFile("Particle", data_dir + "/one_particle_input");
  d.Reserve<Particle>(10, 2);
  EXPECT_THAT([&] { d.Load(); }, ThrowsWith("need 2"));
}

TEST(Datasets, RejectsMissingInput) {
  Datasets d;
  d.Reserve<Particle>(10, 1);
  EXPECT_THAT([&] { d.Load(); }, ThrowsWith("No input specified for Particle"));
}

/* Every member read back through a container equals the source element. */
TEST(Containers, Fill) {
  std::vector<Particle> src = ParticleData().Get<Particle>()[0];
  for (size_t i = 0; i < src.size(); ++i) {
    src[i].id = static_cast<int>(i);
    src[i].charge = static_cast<char>(i % 3);
    src[i].posCovMatrix[i % 3][(i + 1) % 3] = static_cast<double>(i);
  }
  ForEachLayout<Particle>([&]<class C>() {
    C c(src.size(), alignment);
    bench::Fill(c, src);
    size_t mismatches = 0;
    for (size_t i = 0; i < src.size(); ++i) {
      auto r = c[i];
      mismatches += r.id != src[i].id || r.pt != src[i].pt || r.eta != src[i].eta || r.phi != src[i].phi ||
                    r.e != src[i].e || r.charge != src[i].charge || r.posCovMatrix != src[i].posCovMatrix;
    }
    EXPECT_EQ(mismatches, 0u) << C::to_string() << ": elements differ after Fill";
  });
}

template <class K>
class InvariantMass : public testing::Test {};
TYPED_TEST_SUITE(InvariantMass, ParticleKernels);

// The reference for 1000 elements also validates fewer elements
TYPED_TEST(InvariantMass, MatchesReference) {
  auto reference = ReadReference(data_dir + "/particles1_particles2_1000_InvariantMassSequential.validation");
  for (size_t n : {size_t{1000}, size_t{37}}) {
    CheckKernel<TypeParam>(reference, n);
  }
}

// Not registered by default, but kept working
TEST(DeltaR2Pairwise, MatchesReference) {
  CheckKernel<bench::DeltaR2Pairwise>(ReadReference(data_dir + "/particles1_200_DeltaR2Pairwise.validation"), 200);
}
