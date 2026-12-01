// Tests the containers emitted by layouts/generate_datastructures.py,
// For PartitionedContainerContiguous each partition should be allocated contiguously and aligned

#include "test.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>

using namespace layouts::S;

namespace {

constexpr size_t alignment = 64;
constexpr size_t n = 1000;

/* Byte distance from a to b. */
std::ptrdiff_t Gap(const void *a, const void *b) {
  return static_cast<const char *>(b) - static_cast<const char *>(a);
}

/* Byte count as the type of Gap, so the comparisons are not signed vs unsigned. */
constexpr std::ptrdiff_t Bytes(size_t b) { return static_cast<std::ptrdiff_t>(b); }

bool Aligned(const void *p) { return reinterpret_cast<std::uintptr_t>(p) % alignment == 0; }

} // namespace

// Tests AoS-like access
TEST(PartitionedContainer, VectorSum01_32) {
  PartitionedContainer01_32 v1(n, alignment), v2(n, alignment);
  for (size_t i = 0; i < n; i++) {
    v1[i].x = i;
    v1[i].y = i;
    v2[i].x = i;
    v2[i].y = i;
  }
  for (size_t i = 0; i < n; i++) {
    float sum = v1[i].x + v1[i].y + v2[i].x + v2[i].y;
    ASSERT_EQ(sum, i * 4) << "at index " << i;
  }
}

// Tests AoS-like access
TEST(PartitionedContainerContiguous, VectorSum01_32) {
  PartitionedContainerContiguous01_32 v1(n, alignment), v2(n, alignment);
  for (size_t i = 0; i < n; i++) {
    v1[i].x = i;
    v1[i].y = i;
    v2[i].x = i;
    v2[i].y = i;
  }
  for (size_t i = 0; i < n; i++) {
    float sum = v1[i].x + v1[i].y + v2[i].x + v2[i].y;
    ASSERT_EQ(sum, i * 4) << "at index " << i;
  }
}

///////////////////

template <class T>
void ExpectFieldOrdering_01_32() {
  T p(n, alignment);
  EXPECT_EQ(Gap(&p[0].x, &p[0].y), Bytes(sizeof(double))) << "x[0] to y[0]";
  EXPECT_EQ(Gap(&p[0].y, &p[1].x), Bytes(sizeof(double))) << "y[0] to x[1]";
  EXPECT_EQ(Gap(&p[0].w, &p[0].z), Bytes(sizeof(float))) << "w[0] to z[0]";
  EXPECT_EQ(Gap(&p[0].z, &p[1].w), Bytes(sizeof(float))) << "z[0] to w[1]";
}

TEST(PartitionedContainerContiguous, ExpectFieldOrdering_01_32) {
  ExpectFieldOrdering_01_32<PartitionedContainerContiguous01_32>();
}
TEST(PartitionedContainer, ExpectFieldOrdering_01_32) { ExpectFieldOrdering_01_32<PartitionedContainer01_32>(); }

///////////////////

template <class T>
void ExpectFieldOrdering_0_1_2_3() {
  T p(n, alignment);
  EXPECT_EQ(Gap(&p[0].x, &p[1].x), Bytes(sizeof(int)));
  EXPECT_EQ(Gap(&p[0].y, &p[1].y), Bytes(sizeof(double)));
  EXPECT_EQ(Gap(&p[0].z, &p[1].z), Bytes(sizeof(float)));
  EXPECT_EQ(Gap(&p[0].w, &p[1].w), Bytes(sizeof(char)));
}

TEST(PartitionedContainerContiguous, ExpectFieldOrdering_0_1_2_3) {
  ExpectFieldOrdering_0_1_2_3<PartitionedContainerContiguous0_1_2_3>();
}
TEST(PartitionedContainer, ExpectFieldOrdering_0_1_2_3) { ExpectFieldOrdering_0_1_2_3<PartitionedContainer0_1_2_3>(); }

///////////////////

// The partitions are allocated in one contiguous block
TEST(PartitionedContainerContiguous, ContiguousAllocation01_32) {
  PartitionedContainerContiguous01_32 p(n, alignment);
  EXPECT_EQ(Gap(&p[n - 1].y + 1, &p[0].w), 0) << "second partition does not start where the first ends";
}

// The partitions are allocated in one contiguous block
TEST(PartitionedContainerContiguous, ContiguousAllocation0_1_2_3) {
  PartitionedContainerContiguous0_1_2_3 p(n, alignment);
  EXPECT_EQ(Gap(&p[0].x, &p[0].y), Bytes(AlignSize(n * sizeof(int), alignment))) << "y does not follow x";
  EXPECT_EQ(Gap(&p[0].y, &p[0].z), Bytes(AlignSize(n * sizeof(double), alignment))) << "z does not follow y";
  EXPECT_EQ(Gap(&p[0].z, &p[0].w), Bytes(AlignSize(n * sizeof(float), alignment))) << "w does not follow z";
}

///////////////////
template <class T>
void ExpectPartitionsAligned_0_1_23() {
  T p(n, alignment);
  EXPECT_TRUE(Aligned(&p[0].x)) << "x";
  EXPECT_TRUE(Aligned(&p[0].y)) << "y";
  EXPECT_TRUE(Aligned(&p[0].z)) << "z";
}
TEST(PartitionedContainerContiguous, Alignment0_1_23) {
  ExpectPartitionsAligned_0_1_23<PartitionedContainerContiguous0_1_23>();
}
TEST(PartitionedContainer, Alignment0_1_23) { ExpectPartitionsAligned_0_1_23<PartitionedContainer0_1_23>(); }
