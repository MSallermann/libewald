#pragma once
/** @file ewald/evaluation.hpp
 * @brief Start here for prepared direct-Ewald or PME field evaluation.
 *
 * Construct a PreparedPlan from a cell, numerical settings, and an ordered list
 * of FieldKernel objects. Allocate a Workspace with make_workspace(), then call
 * evaluate_into() with borrowed positions/sources, one FieldOutput per kernel,
 * neighbor candidates, and an executor. Reuse preparation and scratch between
 * evaluations. Direct Ewald and PME use the same evaluation method; PME adds an
 * FFT backend and interpolation policy at construction.
 *
 * Read evaluation/config.hpp for numerical settings, evaluation/field.hpp for
 * views, output contexts and stage selection, then evaluation/plan.hpp for the
 * lifecycle and orchestration. examples/prepared_plan.cpp is a complete program;
 * docs/workflow.rst covers repeated evaluation and cell updates. The source-tree
 * reading guide is include/README.md.
 *
 * @see PreparedPlan, FieldKernel, FieldOutput, EwaldStage, WriteMode
 */
#include <libewald/ewald/evaluation/plan.hpp>
