#include <catch2/catch_test_macros.hpp>
#include <libewald/ewald.hpp>

TEST_CASE("hello returns the placeholder value", "[hello]") { REQUIRE(libewald::hello() == 42); }
