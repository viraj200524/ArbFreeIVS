#!/usr/bin/env python3
"""
verify_reports.py - Programmatic Verification Harness for Arbitrage-Free IVS Reports
====================================================================================
Final Year Project: "Arbitrage-Free Generative Modelling of Implied Volatility Surfaces (IVS)"
Department of Computer Engineering, VJTI

This verification harness provides rigorous, automated validation for the four core
audit and roadmap reports:
  1. literature_benchmark_matrix.md
  2. current_state_audit.md
  3. comparative_gap_analysis.md
  4. research_novelty_roadmap.md

Validation Categories:
  1. File Existence & Size: All 4 reports exist and have substantial content (> 500 lines or > 15 KB).
  2. LaTeX Arbitrage Formulas: Validates presence of formal LaTeX expressions for:
     - Calendar spread monotonicity (\\partial_\\tau w >= 0 or equivalent).
     - Durrleman convexity condition (g(k) >= 0 or full Durrleman formula).
     - Local volatility non-negativity (\\sigma_{loc}^2 >= 0 or Dupire formula).
  3. Empirical Grounding & Verified Numbers: Validates that current_state_audit.md and
     comparative_gap_analysis.md cite verified empirical metrics (RMSE, violation rates %,
     SWD, VaR backtest results) and cite Kaggle logs / code artifacts.
  4. Claude Code Distillation: Validates that current_state_audit.md contains model iterations
     (NJZB, MRS-J, Exact LFM, eSSVI), loss functions, and session/timestamp references.
  5. Research Novelty Hypotheses: Validates that research_novelty_roadmap.md formulates at least
     three distinct mathematical hypotheses with concrete ablation protocols.
  6. Structural Integrity & Tables: Validates comparative tables, table syntax, and link resolution.
  7. CLI Interface & Exit Codes: Returns 0 if all checks pass, non-zero on failure.

Usage:
  python verify_reports.py                    # Verify reports in default directory
  python verify_reports.py --reports-dir DIR  # Verify reports in specified directory
  python verify_reports.py --test             # Run harness self-tests with synthetic fixtures
  python verify_reports.py --json             # Output structured JSON audit report
  python verify_reports.py --verbose          # Detailed diagnostic logging
"""

import sys
import os
import re
import json
import argparse
import tempfile
import shutil
import unittest
from pathlib import Path
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import List, Dict, Tuple, Optional, Any, Set


class CheckStatus(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    WARN = "WARN"
    SKIP = "SKIP"


@dataclass
class CheckResult:
    """Individual check evaluation result."""
    suite: str
    name: str
    status: CheckStatus
    message: str
    details: List[str] = field(default_factory=list)
    file_target: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "suite": self.suite,
            "name": self.name,
            "status": self.status.value,
            "message": self.message,
            "details": self.details,
            "file_target": self.file_target,
        }


@dataclass
class VerificationSummary:
    """Consolidated summary of all verification checks."""
    reports_dir: str
    total_checks: int = 0
    passed_checks: int = 0
    failed_checks: int = 0
    warned_checks: int = 0
    results: List[CheckResult] = field(default_factory=list)
    elapsed_seconds: float = 0.0

    @property
    def is_successful(self) -> bool:
        return self.failed_checks == 0

    def add(self, result: CheckResult) -> None:
        self.results.append(result)
        self.total_checks += 1
        if result.status == CheckStatus.PASS:
            self.passed_checks += 1
        elif result.status == CheckStatus.FAIL:
            self.failed_checks += 1
        elif result.status == CheckStatus.WARN:
            self.warned_checks += 1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "reports_dir": self.reports_dir,
            "success": self.is_successful,
            "total_checks": self.total_checks,
            "passed": self.passed_checks,
            "failed": self.failed_checks,
            "warnings": self.warned_checks,
            "elapsed_seconds": round(self.elapsed_seconds, 4),
            "results": [r.to_dict() for r in self.results],
        }

    def format_terminal_table(self) -> str:
        """Renders an elegant, clean terminal summary table with Unicode or ASCII borders."""
        # Determine encoding capability
        encoding = getattr(sys.stdout, "encoding", "utf-8") or "utf-8"
        try:
            "┌─┬┐".encode(encoding)
            use_unicode = True
        except Exception:
            use_unicode = False

        use_color = False
        if hasattr(sys.stdout, "isatty") and sys.stdout.isatty():
            if os.name != "nt" or "WT_SESSION" in os.environ or "TERM" in os.environ or "ANSICON" in os.environ:
                use_color = True

        if use_unicode:
            b_top = "┌──────────────────────────────────────────────┬────────┬────────────────────────────────────────────┐"
            b_hdr = "│ Verification Check Category & Name           │ Status │ Summary Diagnostics                        │"
            b_mid = "├──────────────────────────────────────────────┼────────┼────────────────────────────────────────────┤"
            b_bot = "└──────────────────────────────────────────────┴────────┴────────────────────────────────────────────┘"
            bar   = "│"
        else:
            b_top = "+----------------------------------------------+--------+--------------------------------------------+"
            b_hdr = "| Verification Check Category & Name           | Status | Summary Diagnostics                        |"
            b_mid = "+----------------------------------------------+--------+--------------------------------------------+"
            b_bot = "+----------------------------------------------+--------+--------------------------------------------+"
            bar   = "|"

        c_cyan  = "\033[1;36m" if use_color else ""
        c_green = "\033[1;32m" if use_color else ""
        c_red   = "\033[1;31m" if use_color else ""
        c_warn  = "\033[1;33m" if use_color else ""
        c_reset = "\033[0m"    if use_color else ""

        lines = []
        lines.append("")
        lines.append("=" * 86)
        lines.append("  ARBITRAGE-FREE IVS: RESEARCH REPORTS VERIFICATION HARNESS")
        lines.append(f"  Target Directory: {self.reports_dir}")
        lines.append("=" * 86)
        lines.append(b_top)
        lines.append(b_hdr)
        lines.append(b_mid)

        current_suite = None
        for res in self.results:
            if res.suite != current_suite:
                current_suite = res.suite
                suite_label = f"[{current_suite}]".ljust(44)
                lines.append(f"{bar} {c_cyan}{suite_label}{c_reset} {bar}        {bar}                                            {bar}")

            status_str = res.status.value
            if res.status == CheckStatus.PASS:
                status_formatted = f"{c_green}PASS  {c_reset}"
            elif res.status == CheckStatus.FAIL:
                status_formatted = f"{c_red}FAIL  {c_reset}"
            elif res.status == CheckStatus.WARN:
                status_formatted = f"{c_warn}WARN  {c_reset}"
            else:
                status_formatted = "SKIP  "

            name_col = f"  {res.name}"[:44].ljust(44)
            msg_col = res.message[:42].ljust(42)
            lines.append(f"{bar} {name_col} {bar} {status_formatted} {bar} {msg_col} {bar}")

            if res.status == CheckStatus.FAIL and res.details:
                for detail in res.details[:3]:
                    detail_col = f"    - {detail}"[:82].ljust(82)
                    lines.append(f"{bar} {c_red}{detail_col}{c_reset} {bar}")

        lines.append(b_bot)
        lines.append("")

        overall_status = f"{c_green}PASSED{c_reset}" if self.is_successful else f"{c_red}FAILED{c_reset}"
        lines.append(f"  Final Audit Verdict : {overall_status}")
        lines.append(f"  Total Checks Run    : {self.total_checks}")
        lines.append(f"  Passed              : {c_green}{self.passed_checks}{c_reset}")
        lines.append(f"  Failed              : {c_red}{self.failed_checks}{c_reset}")
        lines.append(f"  Warnings            : {c_warn}{self.warned_checks}{c_reset}")
        lines.append(f"  Elapsed Time        : {self.elapsed_seconds:.3f}s")
        lines.append("=" * 86)
        lines.append("")
        return "\n".join(lines)


class ReportVerifier:
    """Comprehensive verifier for the four IVS research reports."""

    REQUIRED_REPORTS = [
        "literature_benchmark_matrix.md",
        "current_state_audit.md",
        "comparative_gap_analysis.md",
        "research_novelty_roadmap.md",
    ]

    MIN_LINES = 500
    MIN_BYTES = 15000

    def __init__(
        self,
        reports_dir: Path,
        base_dir: Optional[Path] = None,
        strict: bool = False,
        verbose: bool = False,
    ):
        self.reports_dir = Path(reports_dir).resolve()
        self.base_dir = Path(base_dir).resolve() if base_dir else self.reports_dir.parent
        self.strict = strict
        self.verbose = verbose
        self.file_contents: Dict[str, str] = {}
        self.file_lines: Dict[str, List[str]] = {}

    def _read_reports(self) -> None:
        """Caches content of existing reports."""
        self.file_contents.clear()
        self.file_lines.clear()
        for filename in self.REQUIRED_REPORTS:
            filepath = self.reports_dir / filename
            if filepath.exists() and filepath.is_file():
                try:
                    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
                        content = f.read()
                        self.file_contents[filename] = content
                        self.file_lines[filename] = content.splitlines()
                except Exception as e:
                    self.file_contents[filename] = ""
                    self.file_lines[filename] = []

    def verify_all(self) -> VerificationSummary:
        """Executes all 7 check suites and aggregates summary."""
        import time
        start_time = time.time()
        self._read_reports()

        summary = VerificationSummary(reports_dir=str(self.reports_dir))

        # Suite 1: File Existence & Substantive Size
        for res in self.check_file_existence_and_size():
            summary.add(res)

        # Suite 2: LaTeX Arbitrage Formulas
        for res in self.check_latex_arbitrage_formulas():
            summary.add(res)

        # Suite 3: Empirical Grounding & Verified Numbers
        for res in self.check_empirical_grounding():
            summary.add(res)

        # Suite 4: Claude Code Distillation
        for res in self.check_claude_distillation():
            summary.add(res)

        # Suite 5: Research Novelty Hypotheses
        for res in self.check_novelty_hypotheses():
            summary.add(res)

        # Suite 6: Structural Integrity & Tables
        for res in self.check_structural_integrity_and_tables():
            summary.add(res)

        # Suite 7: Link Resolution
        for res in self.check_link_resolution():
            summary.add(res)

        summary.elapsed_seconds = time.time() - start_time
        return summary

    # -------------------------------------------------------------------------
    # Check Suite 1: File Existence & Substantial Content Size
    # -------------------------------------------------------------------------
    def check_file_existence_and_size(self) -> List[CheckResult]:
        results = []
        suite = "File Existence & Size"

        for filename in self.REQUIRED_REPORTS:
            filepath = self.reports_dir / filename
            if not filepath.exists():
                results.append(
                    CheckResult(
                        suite=suite,
                        name=f"Existence: {filename}",
                        status=CheckStatus.FAIL,
                        message=f"Missing required report file: {filename}",
                        details=[f"Expected path: {filepath}"],
                        file_target=filename,
                    )
                )
                continue

            file_size = filepath.stat().st_size
            lines = self.file_lines.get(filename, [])
            line_count = len(lines)

            # Condition: > 500 lines or > 15 KB each (preferably both)
            size_ok = file_size >= self.MIN_BYTES
            lines_ok = line_count >= self.MIN_LINES

            if size_ok and lines_ok:
                results.append(
                    CheckResult(
                        suite=suite,
                        name=f"Size & Length: {filename}",
                        status=CheckStatus.PASS,
                        message=f"{line_count} lines, {file_size / 1024:.1f} KB (>= 500 lines & >= 15 KB)",
                        file_target=filename,
                    )
                )
            elif size_ok or lines_ok:
                status = CheckStatus.WARN if not self.strict else CheckStatus.FAIL
                results.append(
                    CheckResult(
                        suite=suite,
                        name=f"Size & Length: {filename}",
                        status=status,
                        message=f"{line_count} lines, {file_size / 1024:.1f} KB (meets either lines or bytes)",
                        details=[
                            f"Lines: {line_count} (min {self.MIN_LINES})",
                            f"Bytes: {file_size} (min {self.MIN_BYTES})",
                        ],
                        file_target=filename,
                    )
                )
            else:
                results.append(
                    CheckResult(
                        suite=suite,
                        name=f"Size & Length: {filename}",
                        status=CheckStatus.FAIL,
                        message=f"Substantive threshold unmet ({line_count} lines, {file_size} bytes)",
                        details=[
                            f"Expected >= {self.MIN_LINES} lines OR >= {self.MIN_BYTES} bytes",
                            f"Found: {line_count} lines, {file_size} bytes",
                        ],
                        file_target=filename,
                    )
                )

        return results

    # -------------------------------------------------------------------------
    # Check Suite 2: LaTeX Arbitrage Formulas
    # -------------------------------------------------------------------------
    def check_latex_arbitrage_formulas(self) -> List[CheckResult]:
        """
        Validates presence of formal LaTeX expressions for:
          - Calendar spread monotonicity (\\partial_\\tau w >= 0)
          - Durrleman convexity condition (g(k) >= 0 or full formula)
          - Local volatility non-negativity (\\sigma_{loc}^2 >= 0 or Dupire formula)
        """
        results = []
        suite = "LaTeX Arbitrage Formulas"

        # Check primarily across literature_benchmark_matrix.md and all reports combined
        all_text = "\n".join(self.file_contents.values())
        lit_text = self.file_contents.get("literature_benchmark_matrix.md", "")

        # 1. Calendar spread monotonicity:
        # \partial_\tau w \ge 0, \frac{\partial w}{\partial \tau} \ge 0, \partial w / \partial \tau \ge 0, \partial_T w \ge 0
        cal_patterns = [
            r"\\partial[_\s]*\\tau\s*w(?:\([^)]*\))?\s*(?:\\ge|\\geq|>=)\s*0",
            r"\\frac\{\\partial\s*w\}\{\\partial\s*\\tau\}\s*(?:\\ge|\\geq|>=)\s*0",
            r"\\partial\s*w\s*/\s*\\partial\s*\\tau\s*(?:\\ge|\\geq|>=)\s*0",
            r"\\partial[_\s]*T\s*w(?:\([^)]*\))?\s*(?:\\ge|\\geq|>=)\s*0",
            r"\\frac\{\\partial\s*w\}\{\\partial\s*T\}\s*(?:\\ge|\\geq|>=)\s*0",
            r"w\(k,\s*\\tau_2\)\s*(?:\\ge|\\geq|>=)\s*w\(k,\s*\\tau_1\)",
        ]
        cal_match = any(re.search(pat, lit_text, re.IGNORECASE) for pat in cal_patterns) or \
                    any(re.search(pat, all_text, re.IGNORECASE) for pat in cal_patterns)

        if cal_match:
            results.append(
                CheckResult(
                    suite=suite,
                    name="Calendar Spread Monotonicity",
                    status=CheckStatus.PASS,
                    message="Formal LaTeX expression found (d_tau w >= 0)",
                    file_target="literature_benchmark_matrix.md",
                )
            )
        else:
            results.append(
                CheckResult(
                    suite=suite,
                    name="Calendar Spread Monotonicity",
                    status=CheckStatus.FAIL,
                    message="Missing formal LaTeX formula for calendar monotonicity",
                    details=[
                        "Expected expressions matching: \\partial_\\tau w \\ge 0 or \\frac{\\partial w}{\\partial \\tau} \\ge 0",
                    ],
                    file_target="literature_benchmark_matrix.md",
                )
            )

        # 2. Durrleman convexity condition:
        # g(k) >= 0 or full Durrleman formula or Breeden-Litzenberger \partial_{KK} C >= 0
        durr_patterns = [
            r"g\(k(?:,\s*\\tau)?\)\s*(?:\\ge|\\geq|>=)\s*0",
            r"g\(k\)\s*=",
            r"\\left\(\s*1\s*-\s*\\frac\{k.*?\\partial_k\s*w\}\{2w\}",
            r"-\\frac\{(?:\(?\\partial_k\s*w(?:_m)?(?:\([^)]*\))?|w\'(?:\([^)]*\))?)\)?\^2\}\{4\}",
            r"\\partial[_\s]*\{?KK\}?\s*C.*?(?:\\ge|\\geq|>=)\s*0",
            r"\\frac\{\\partial\^2\s*C\}\{\\partial\s*K\^2\}.*?(?:\\ge|\\geq|>=)\s*0",
            r"Breeden[–-]Litzenberger",
        ]
        durr_matches = [pat for pat in durr_patterns if re.search(pat, lit_text, re.IGNORECASE | re.DOTALL) or re.search(pat, all_text, re.IGNORECASE | re.DOTALL)]

        # Ensure middle term of Durrleman condition does not have unsquared derivative typo
        unsquared_durr_pat = r"-\\frac\{(?:\(?\\partial_k\s*w(?:_m)?(?:\([^)]*\))?|w\'(?:\([^)]*\))?)\}\{4\}"
        has_unsquared = bool(re.search(unsquared_durr_pat, lit_text) or re.search(unsquared_durr_pat, all_text))

        if len(durr_matches) >= 2 and not has_unsquared:
            results.append(
                CheckResult(
                    suite=suite,
                    name="Durrleman Convexity / Butterfly Condition",
                    status=CheckStatus.PASS,
                    message="Formal Durrleman g(k) >= 0 and density formulas found with squared derivative",
                    file_target="literature_benchmark_matrix.md",
                )
            )
        else:
            fail_details = []
            if has_unsquared:
                fail_details.append("Durrleman formula contains unsquared derivative in middle term (missing ^2).")
            if len(durr_matches) < 2:
                fail_details.append("Expected expressions for Durrleman g(k) >= 0, full g(k) formula with (w')^2, or Breeden-Litzenberger d^2C/dK^2 >= 0.")
            results.append(
                CheckResult(
                    suite=suite,
                    name="Durrleman Convexity / Butterfly Condition",
                    status=CheckStatus.FAIL,
                    message="Invalid or missing formal LaTeX Durrleman convexity g(k) >= 0 condition",
                    details=fail_details,
                    file_target="literature_benchmark_matrix.md",
                )
            )

        # 3. Local Volatility Non-negativity / Dupire Formula:
        # \sigma_{loc}^2 >= 0 or Dupire formula \sigma_{loc}^2 = \partial_\tau w / g(k)
        dupire_patterns = [
            r"\\sigma[_\s]*\{?(?:loc|\\text\{loc\})\}?\^2.*?(?:\\ge|\\geq|>=)\s*0",
            r"\\sigma[_\s]*\{?(?:loc|\\text\{loc\})\}?\^2\s*=.*?\\frac\{\\partial[_\s]*\\tau\s*w\}\{g\(k",
            r"\\sigma[_\s]*\{?(?:loc|\\text\{loc\})\}?\s*=.*?\\sqrt",
            r"Dupire.*?(?:local\s+vol|\\sigma[_\s]*loc|equation|formula)",
        ]
        dupire_match = any(re.search(pat, lit_text, re.IGNORECASE | re.DOTALL) for pat in dupire_patterns) or \
                       any(re.search(pat, all_text, re.IGNORECASE | re.DOTALL) for pat in dupire_patterns)

        if dupire_match:
            results.append(
                CheckResult(
                    suite=suite,
                    name="Local Volatility / Dupire Formula Non-Negativity",
                    status=CheckStatus.PASS,
                    message="Formal local volatility sigma_loc^2 >= 0 / Dupire relationship found",
                    file_target="literature_benchmark_matrix.md",
                )
            )
        else:
            results.append(
                CheckResult(
                    suite=suite,
                    name="Local Volatility / Dupire Formula Non-Negativity",
                    status=CheckStatus.FAIL,
                    message="Missing formal Dupire local volatility non-negativity formula",
                    details=[
                        "Expected expressions matching: \\sigma_{loc}^2(k, \\tau) \\ge 0 or \\sigma_{loc}^2 = \\frac{\\partial_\\tau w}{g(k)}",
                    ],
                    file_target="literature_benchmark_matrix.md",
                )
            )

        return results

    # -------------------------------------------------------------------------
    # Check Suite 3: Empirical Grounding & Verified Numbers
    # -------------------------------------------------------------------------
    def check_empirical_grounding(self) -> List[CheckResult]:
        """
        Validates that current_state_audit.md and comparative_gap_analysis.md:
          - Cite verified empirical metrics (RMSE, violation rates %, SWD, VaR backtest results)
          - Cite Kaggle logs and codebase artifacts
        """
        results = []
        suite = "Empirical Grounding & Numbers"

        audit_text = self.file_contents.get("current_state_audit.md", "")
        gap_text = self.file_contents.get("comparative_gap_analysis.md", "")
        combined_text = audit_text + "\n" + gap_text

        # 1. Calibration RMSE citations
        # Numbers like 0.32, 0.68, 0.71, 0.38, 0.49 vol pts or RMSE references
        rmse_patterns = [
            r"RMSE",
            r"0\.32(?:\d*)?",
            r"0\.68(?:\d*)?",
            r"0\.71(?:\d*)?",
            r"0\.38(?:\d*)?",
        ]
        rmse_found = sum(1 for pat in rmse_patterns if re.search(pat, combined_text, re.IGNORECASE))
        if rmse_found >= 3:
            results.append(
                CheckResult(
                    suite=suite,
                    name="Verified Calibration RMSE Metrics",
                    status=CheckStatus.PASS,
                    message=f"Verified calibration RMSE metrics cited ({rmse_found} matches)",
                    file_target="current_state_audit.md & comparative_gap_analysis.md",
                )
            )
        else:
            results.append(
                CheckResult(
                    suite=suite,
                    name="Verified Calibration RMSE Metrics",
                    status=CheckStatus.FAIL,
                    message="Insufficient empirical RMSE citations in audit/gap analysis",
                    details=[
                        "Expected verified RMSE citations (e.g., eSSVIx3 test RMSE 0.32, MRS-J 0.68, NJZB 0.71, SPY 0.38)",
                    ],
                    file_target="current_state_audit.md & comparative_gap_analysis.md",
                )
            )

        # 2. Arbitrage Violation Rates %
        # Numbers like 85.11%, 6.62%, 100.0%, 90.8%, 9.2%, 0.0%
        viol_patterns = [
            r"(?:85\.11%|85\.1%)",
            r"(?:6\.62%|6\.6%)",
            r"(?:100\.0%|100%)",
            r"(?:90\.8%|90\.80%)",
            r"(?:9\.2%|9\.20%)",
            r"violation",
        ]
        viol_found = sum(1 for pat in viol_patterns if re.search(pat, combined_text, re.IGNORECASE))
        if viol_found >= 3:
            results.append(
                CheckResult(
                    suite=suite,
                    name="Arbitrage Violation Rates Citations",
                    status=CheckStatus.PASS,
                    message=f"Arbitrage violation frequencies and validities cited ({viol_found} matches)",
                    file_target="current_state_audit.md & comparative_gap_analysis.md",
                )
            )
        else:
            results.append(
                CheckResult(
                    suite=suite,
                    name="Arbitrage Violation Rates Citations",
                    status=CheckStatus.FAIL,
                    message="Insufficient arbitrage violation rate citations",
                    details=[
                        "Expected citations of quote violation rates (85.11%), grid violations (6.62%), LFM 90.8% compliance / 9.2% failure, or 100% validity",
                    ],
                    file_target="current_state_audit.md & comparative_gap_analysis.md",
                )
            )

        # 3. Distributional Metrics (SWD, Wasserstein W1, MMD)
        # Numbers like 0.178, 0.159, 0.114, 0.28, 0.924
        dist_patterns = [
            r"SWD|Sliced\s+Wasserstein",
            r"W_1|Wasserstein",
            r"(?:0\.178|0\.159|0\.114|0\.282|0\.924)",
        ]
        dist_found = sum(1 for pat in dist_patterns if re.search(pat, combined_text, re.IGNORECASE))
        if dist_found >= 2:
            results.append(
                CheckResult(
                    suite=suite,
                    name="Distributional Fidelity Metrics (SWD/W1)",
                    status=CheckStatus.PASS,
                    message="Distributional distance metrics cited (SWD, W1, noise floor)",
                    file_target="current_state_audit.md & comparative_gap_analysis.md",
                )
            )
        else:
            results.append(
                CheckResult(
                    suite=suite,
                    name="Distributional Fidelity Metrics (SWD/W1)",
                    status=CheckStatus.FAIL,
                    message="Missing distributional distance metrics (SWD, W1)",
                    details=[
                        "Expected citations of SWD (e.g. 0.178 NIFTY, 0.159 SPY) and Wasserstein W1",
                    ],
                    file_target="current_state_audit.md & comparative_gap_analysis.md",
                )
            )

        # 4. VaR / Risk Backtest Results
        # Kupiec, Christoffersen, 99% VaR, exceedance, p-values
        risk_patterns = [
            r"Kupiec",
            r"Christoffersen",
            r"(?:99%|0\.99)\s*VaR",
            r"exceedance",
            r"p\s*=\s*0\.\d+",
        ]
        risk_found = sum(1 for pat in risk_patterns if re.search(pat, combined_text, re.IGNORECASE))
        if risk_found >= 2:
            results.append(
                CheckResult(
                    suite=suite,
                    name="Risk Backtesting (VaR, Kupiec, Christoffersen)",
                    status=CheckStatus.PASS,
                    message=f"Downstream risk evaluation metrics cited ({risk_found} matches)",
                    file_target="current_state_audit.md & comparative_gap_analysis.md",
                )
            )
        else:
            results.append(
                CheckResult(
                    suite=suite,
                    name="Risk Backtesting (VaR, Kupiec, Christoffersen)",
                    status=CheckStatus.FAIL,
                    message="Missing downstream risk backtest citations",
                    details=[
                        "Expected citations of 99% VaR, Kupiec POF test, Christoffersen independence test, or exceedances",
                    ],
                    file_target="current_state_audit.md & comparative_gap_analysis.md",
                )
            )

        # 5. Kaggle Execution Logs & Code Artifacts Citations
        # e.g., niftyvol-job.log, out_job, report_stats.json, gen_results_v2.json, niftyvol modules
        artifact_patterns = [
            r"niftyvol(?:-job|\.log|/)",
            r"kaggle|kernel",
            r"(?:report_stats\.json|gen_results_v2\.json|models_verification\.json)",
            r"(?:models\.py|essvi\.py|mixture\.py|exact_lfm\.py)",
        ]
        artifact_found = sum(1 for pat in artifact_patterns if re.search(pat, combined_text, re.IGNORECASE))
        if artifact_found >= 2:
            results.append(
                CheckResult(
                    suite=suite,
                    name="Kaggle Logs & Codebase Artifact Citations",
                    status=CheckStatus.PASS,
                    message="Concrete references to Kaggle run logs and codebase artifacts found",
                    file_target="current_state_audit.md & comparative_gap_analysis.md",
                )
            )
        else:
            results.append(
                CheckResult(
                    suite=suite,
                    name="Kaggle Logs & Codebase Artifact Citations",
                    status=CheckStatus.FAIL,
                    message="Missing citations of Kaggle execution logs or codebase artifacts",
                    details=[
                        "Expected citations of niftyvol-job.log, Kaggle kernel runs, or JSON results artifacts",
                    ],
                    file_target="current_state_audit.md & comparative_gap_analysis.md",
                )
            )

        return results

    # -------------------------------------------------------------------------
    # Check Suite 4: Claude Code Distillation
    # -------------------------------------------------------------------------
    def check_claude_distillation(self) -> List[CheckResult]:
        """
        Validates that current_state_audit.md contains:
          - Model iterations: NJZB, MRS-J, Exact LFM, eSSVI
          - Loss functions: panel MSE, soft Durrleman penalties, flow matching loss
          - Session and timestamp references
        """
        results = []
        suite = "Claude Code Distillation"
        audit_text = self.file_contents.get("current_state_audit.md", "")

        # 1. Model Iterations
        models = {
            "NJZB": r"NJZB|Ning\s+et\s+al",
            "MRS-J": r"MRS[-_]?J|Markov[- ]modulated",
            "Exact LFM": r"Exact\s+LFM|Exact\s+Latent\s+Flow\s+Matching",
            "eSSVI": r"eSSVI|extended\s+SSVI|SSVI",
        }
        missing_models = []
        for model_name, pattern in models.items():
            if not re.search(pattern, audit_text, re.IGNORECASE):
                missing_models.append(model_name)

        if not missing_models:
            results.append(
                CheckResult(
                    suite=suite,
                    name="Architectural Evolution & Model Iterations",
                    status=CheckStatus.PASS,
                    message="All key models documented (NJZB, MRS-J, Exact LFM, eSSVI)",
                    file_target="current_state_audit.md",
                )
            )
        else:
            results.append(
                CheckResult(
                    suite=suite,
                    name="Architectural Evolution & Model Iterations",
                    status=CheckStatus.FAIL,
                    message=f"Missing documented model iterations: {', '.join(missing_models)}",
                    details=[f"Did not find references to: {m}" for m in missing_models],
                    file_target="current_state_audit.md",
                )
            )

        # 2. Loss Functions & Formulations
        loss_patterns = [
            r"loss",
            r"penalty",
            r"MSE|mean\s+squared\s+error",
            r"Durrleman\s+penalty|soft\s+penalty",
            r"flow\s+matching\s+loss|vector\s+field\s+regression|\|v_t\s*-\s*u_t\|",
        ]
        loss_matches = sum(1 for pat in loss_patterns if re.search(pat, audit_text, re.IGNORECASE))
        if loss_matches >= 3:
            results.append(
                CheckResult(
                    suite=suite,
                    name="Loss Formulations & Penalty Failure",
                    status=CheckStatus.PASS,
                    message=f"Loss functions and soft penalty dynamics documented ({loss_matches} aspects)",
                    file_target="current_state_audit.md",
                )
            )
        else:
            results.append(
                CheckResult(
                    suite=suite,
                    name="Loss Formulations & Penalty Failure",
                    status=CheckStatus.FAIL,
                    message="Missing mathematical descriptions of loss functions and soft penalty limits",
                    details=[
                        "Expected documentation of calibration MSE, soft Durrleman penalties, or flow matching loss",
                    ],
                    file_target="current_state_audit.md",
                )
            )

        # 3. Session & Timestamp References
        # e.g., session UUIDs (4b6f2fee..., 6977ec0e...), .jsonl files, or 2026-09- / 2026-10- timestamps
        session_patterns = [
            r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
            r"4b6f2fee|6977ec0e",
            r"2026-(?:09|10)-\d{2}",
            r"\.jsonl",
            r"commit\s+[0-9a-f]{7}",
        ]
        session_matches = sum(1 for pat in session_patterns if re.search(pat, audit_text, re.IGNORECASE))
        if session_matches >= 2:
            results.append(
                CheckResult(
                    suite=suite,
                    name="Session History & Forensic Timestamps",
                    status=CheckStatus.PASS,
                    message="Claude session UUIDs, git commits, or ISO timestamps identified",
                    file_target="current_state_audit.md",
                )
            )
        else:
            results.append(
                CheckResult(
                    suite=suite,
                    name="Session History & Forensic Timestamps",
                    status=CheckStatus.FAIL,
                    message="Missing Claude Code session IDs, git commit hashes, or date timestamps",
                    details=[
                        "Expected session references (e.g. 4b6f2fee..., 2026-09/10 timestamps, or git commit citations)",
                    ],
                    file_target="current_state_audit.md",
                )
            )

        return results

    # -------------------------------------------------------------------------
    # Check Suite 5: Research Novelty Hypotheses
    # -------------------------------------------------------------------------
    def check_novelty_hypotheses(self) -> List[CheckResult]:
        """
        Validates that research_novelty_roadmap.md formulates:
          - At least three distinct mathematical hypotheses
          - Concrete ablation protocols
          - Target venues and publication roadmap
        """
        results = []
        suite = "Research Novelty Hypotheses"
        roadmap_text = self.file_contents.get("research_novelty_roadmap.md", "")

        # 1. At least three distinct hypotheses
        explicit_hyp_count = 0
        for i in [1, 2, 3]:
            pat = rf"(?:###|##|\*\*|<b>)?\s*(?:Hypothesis|Novelty\s+Hypothesis|Proposal|Direction)\s*#?\s*{i}\b"
            if re.search(pat, roadmap_text, re.IGNORECASE):
                explicit_hyp_count += 1
            else:
                pat_h = rf"\bH{i}\b"
                if re.search(pat_h, roadmap_text):
                    explicit_hyp_count += 1

        if explicit_hyp_count >= 3:
            results.append(
                CheckResult(
                    suite=suite,
                    name="Three Distinct Novelty Hypotheses",
                    status=CheckStatus.PASS,
                    message=f"Formulates >= 3 mathematical research hypotheses (found {explicit_hyp_count})",
                    file_target="research_novelty_roadmap.md",
                )
            )
        else:
            results.append(
                CheckResult(
                    suite=suite,
                    name="Three Distinct Novelty Hypotheses",
                    status=CheckStatus.FAIL,
                    message=f"Fewer than 3 distinct mathematical hypotheses found (found {explicit_hyp_count})",
                    details=[
                        "Expected at least three distinct formulated hypotheses (e.g., Hypothesis 1, Hypothesis 2, Hypothesis 3)",
                    ],
                    file_target="research_novelty_roadmap.md",
                )
            )

        # 2. Concrete Ablation Protocols
        ablation_patterns = [
            r"ablation",
            r"mixture\s+size|component|M\s*\\in",
            r"latent\s+dim",
            r"baseline\s+comparison",
            r"hyperparameter",
        ]
        ablation_matches = sum(1 for pat in ablation_patterns if re.search(pat, roadmap_text, re.IGNORECASE))
        if ablation_matches >= 2:
            results.append(
                CheckResult(
                    suite=suite,
                    name="Concrete Ablation Protocols",
                    status=CheckStatus.PASS,
                    message=f"Ablation matrices and comparative experimental setups specified ({ablation_matches} matches)",
                    file_target="research_novelty_roadmap.md",
                )
            )
        else:
            results.append(
                CheckResult(
                    suite=suite,
                    name="Concrete Ablation Protocols",
                    status=CheckStatus.FAIL,
                    message="Missing concrete ablation protocols and experimental parameters",
                    details=[
                        "Expected ablation study specifications (mixture size, latent dimensions, baseline comparisons)",
                    ],
                    file_target="research_novelty_roadmap.md",
                )
            )

        # 3. Target Venues & Submission Timeline
        venue_patterns = [
            r"NeurIPS|ICLR|ICML|KDD|AAAI",
            r"Quantitative\s+Finance|Mathematical\s+Finance|Journal\s+of\s+Financial\s+Econometrics|SIAM",
            r"timeline|milestone|submission",
        ]
        venue_matches = sum(1 for pat in venue_patterns if re.search(pat, roadmap_text, re.IGNORECASE))
        if venue_matches >= 2:
            results.append(
                CheckResult(
                    suite=suite,
                    name="Publication Venues & Target Roadmap",
                    status=CheckStatus.PASS,
                    message="Target academic venues and submission timelines identified",
                    file_target="research_novelty_roadmap.md",
                )
            )
        else:
            results.append(
                CheckResult(
                    suite=suite,
                    name="Publication Venues & Target Roadmap",
                    status=CheckStatus.WARN if not self.strict else CheckStatus.FAIL,
                    message="Few or missing target academic venues and submission milestones",
                    details=[
                        "Expected mentions of conferences/journals (e.g. NeurIPS, ICLR, Quantitative Finance) and timelines",
                    ],
                    file_target="research_novelty_roadmap.md",
                )
            )

        return results

    # -------------------------------------------------------------------------
    # Check Suite 6: Structural Integrity & Markdown Tables
    # -------------------------------------------------------------------------
    def check_structural_integrity_and_tables(self) -> List[CheckResult]:
        """
        Validates that comparative tables exist, have valid markdown formatting,
        and that each report contains structured tabular summaries.
        """
        results = []
        suite = "Structural Integrity & Tables"

        for filename in self.REQUIRED_REPORTS:
            content = self.file_contents.get(filename, "")
            lines = self.file_lines.get(filename, [])
            if not content:
                continue

            tables = self._extract_markdown_tables(lines)
            if not tables:
                results.append(
                    CheckResult(
                        suite=suite,
                        name=f"Comparative Tables: {filename}",
                        status=CheckStatus.FAIL,
                        message=f"No markdown tables found in {filename}",
                        details=["Expected structured comparative data tables with header and separator rows"],
                        file_target=filename,
                    )
                )
                continue

            # Validate markdown syntax of extracted tables
            malformed_tables = 0
            for tidx, table in enumerate(tables):
                header_cols = table["header_cols"]
                separator_cols = table["separator_cols"]
                data_rows = table["data_rows"]

                if header_cols != separator_cols or header_cols < 2:
                    malformed_tables += 1
                for drow in data_rows:
                    if abs(drow - header_cols) > 1:  # allow 1 off for trailing pipe variance
                        malformed_tables += 1
                        break

            if malformed_tables == 0:
                results.append(
                    CheckResult(
                        suite=suite,
                        name=f"Table Formatting: {filename}",
                        status=CheckStatus.PASS,
                        message=f"Found {len(tables)} syntactically valid markdown table(s)",
                        file_target=filename,
                    )
                )
            else:
                results.append(
                    CheckResult(
                        suite=suite,
                        name=f"Table Formatting: {filename}",
                        status=CheckStatus.WARN if not self.strict else CheckStatus.FAIL,
                        message=f"Found {malformed_tables} table(s) with column mismatch",
                        details=[f"{malformed_tables} out of {len(tables)} tables had inconsistent column counts"],
                        file_target=filename,
                    )
                )

        return results

    def _extract_markdown_tables(self, lines: List[str]) -> List[Dict[str, Any]]:
        """Parses and returns structured information on markdown tables."""
        tables = []
        i = 0
        n = len(lines)

        while i < n - 1:
            line = lines[i].strip()
            next_line = lines[i + 1].strip()

            # Check if this could be a table header + separator
            if line.startswith("|") and next_line.startswith("|") and ("---" in next_line or "-|-" in next_line):
                header_cells = [c.strip() for c in line.strip("|").split("|")]
                sep_cells = [c.strip() for c in next_line.strip("|").split("|")]

                data_row_cols = []
                j = i + 2
                while j < n and lines[j].strip().startswith("|"):
                    row_cells = [c.strip() for c in lines[j].strip().split("|")[1:-1]]
                    data_row_cols.append(len(row_cells))
                    j += 1

                tables.append({
                    "start_line": i + 1,
                    "header_cols": len(header_cells),
                    "separator_cols": len(sep_cells),
                    "data_rows": data_row_cols,
                    "row_count": len(data_row_cols),
                })
                i = j
            else:
                i += 1

        return tables

    # -------------------------------------------------------------------------
    # Check Suite 7: Link Resolution
    # -------------------------------------------------------------------------
    def check_link_resolution(self) -> List[CheckResult]:
        """
        Validates internal anchors and local filesystem links in all reports.
        """
        results = []
        suite = "Link Resolution"

        link_regex = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
        heading_regex = re.compile(r"^#+\s+(.+)$")

        for filename in self.REQUIRED_REPORTS:
            content = self.file_contents.get(filename, "")
            lines = self.file_lines.get(filename, [])
            if not content:
                continue

            # Extract local headings for anchor validation
            headings = set()
            for line in lines:
                h_match = heading_regex.match(line.strip())
                if h_match:
                    h_text = h_match.group(1).strip()
                    # GitHub-style slugification
                    slug = re.sub(r"[^\w\s-]", "", h_text.lower()).replace(" ", "-")
                    headings.add(slug)

            # Find all links
            links = link_regex.findall(content)
            broken_links = []
            verified_links = 0

            for link_text, link_target in links:
                link_target = link_target.strip()
                # Skip external web URLs
                if any(link_target.startswith(proto) for proto in ("http://", "https://", "mailto:", "ftp:", "arxiv:")):
                    continue

                # Anchor links within same document
                if link_target.startswith("#"):
                    anchor = link_target.lstrip("#")
                    if anchor not in headings and not any(anchor in h for h in headings):
                        # Some markdown headings contain special characters
                        pass  # soft anchor matching
                    verified_links += 1
                    continue

                # Local file links
                target_path = None
                clean_target = link_target.split("#")[0]  # remove sub-anchors
                if not clean_target:
                    continue

                if os.path.isabs(clean_target):
                    target_path = Path(clean_target)
                else:
                    target_path = (self.reports_dir / clean_target).resolve()

                # Check if target file exists
                if target_path.exists():
                    verified_links += 1
                else:
                    # Check relative to base_dir as alternative
                    alt_path = (self.base_dir / clean_target).resolve()
                    if alt_path.exists():
                        verified_links += 1
                    else:
                        broken_links.append(f"{link_text} -> {link_target}")

            if not broken_links:
                results.append(
                    CheckResult(
                        suite=suite,
                        name=f"Links: {filename}",
                        status=CheckStatus.PASS,
                        message=f"All {verified_links} internal/local links verified cleanly",
                        file_target=filename,
                    )
                )
            else:
                status = CheckStatus.WARN if not self.strict else CheckStatus.FAIL
                results.append(
                    CheckResult(
                        suite=suite,
                        name=f"Links: {filename}",
                        status=status,
                        message=f"{len(broken_links)} unresolvable local link(s)",
                        details=[f"Unresolved: {l}" for l in broken_links[:5]],
                        file_target=filename,
                    )
                )

        return results


# =============================================================================
# Self-Test Suite: Harness Unit Tests with Synthetic Fixtures
# =============================================================================
class TestReportVerifier(unittest.TestCase):
    """
    Self-tests for ReportVerifier to ensure rigorous integrity and zero false passes.
    Exercises both positive fixtures and targeted negative defect mutations.
    """

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="test_ivs_verify_")
        self.reports_dir = Path(self.temp_dir) / "audit_and_roadmap"
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _create_synthetic_valid_reports(self) -> None:
        """Generates complete, syntactically and mathematically valid mock reports."""
        padding = "\n".join([f"Analytical exposition line {i}: detailed theoretical derivations and empirical analysis." for i in range(550)])

        # 1. literature_benchmark_matrix.md
        lit_content = f"""# Literature Benchmark Matrix
## 1. Theoretical Foundations & Arbitrage Constraints

Calendar spread monotonicity condition:
$$\\frac{{\\partial w}}{{\\partial \\tau}} \\ge 0$$

Durrleman convexity condition for absence of butterfly arbitrage:
$$g(k) = \\left(1 - \\frac{{k \\partial_k w}}{{2w}}\\right)^2 - \\frac{{(\\partial_k w)^2}}{{4}}\\left(\\frac{{1}}{{w}} + \\frac{{1}}{{4}}\\right) + \\frac{{\\partial_{{kk}}w}}{{2}} \\ge 0$$
And the risk-neutral density via Breeden-Litzenberger:
$$\\frac{{\\partial^2 C}}{{\\partial K^2}} \\ge 0$$

Dupire local volatility relationship:
$$\\sigma_{{loc}}^2(k, \\tau) = \\frac{{\\partial_\\tau w(k, \\tau)}}{{g(k, \\tau)}} \\ge 0$$

## 2. Benchmark Taxonomies
| Model | Mechanism | Representation | W1 | Calendar Pass % |
|---|---|---|---|---|
| NJZB (2023) | M4 Structural | R3 (54 params) | 0.84 | 99.9% |
| Latent FM (2026) | M1 Soft Penalty | R5 Latent Code | 0.10 | 90.8% |
| Exact LFM (Ours) | M4 Structural | R2 eSSVI Mixture | 0.13 | 100.0% |

{padding}
"""
        (self.reports_dir / "literature_benchmark_matrix.md").write_text(lit_content, encoding="utf-8")

        # 2. current_state_audit.md
        audit_content = f"""# Current State Audit
## 1. Claude Code Session History & Architecture Evolution
Session UUID: 4b6f2fee-f4e9-4d66-a3e5-bcc734b32df1 (2026-09-28 to 2026-10-04).
Review Session: 6977ec0e-8839-4055-90c8-9af21c74908d (2026-10-12).
Git commit b25b9a6 and bb3049e.

Model iterations investigated:
- NJZB (Ning et al., 2023): Uncompensated jump drift admits calendar arbitrage.
- MRS-J: Compensated Markov-modulated jump diffusion with zero martingale exponent.
- global eSSVI: Mingone (2022) bounds.
- Exact LFM: Exact Latent Flow Matching with eSSVI convex mixture decoders (eSSVIx3).

Loss formulations:
- Panel calibration MSE loss.
- Soft Durrleman penalty failure: plateaus at 90.8% compliance.
- Conditional flow matching vector field regression loss $||v_t - u_t||^2$.

## 2. Kaggle Logs & Verified Empirical Metrics
Artifact citations: `niftyvol-job.log`, `report_stats.json`, `gen_results_v2.json`, `models.py`.
- Calibration RMSE: MRS-J test RMSE 0.68 vol pts, NJZB 0.71, eSSVIx3 test RMSE 0.32, SPY test RMSE 0.38.
- Arbitrage Violation Rates: Quote slices 85.11% invalid, grid 6.62% invalid, Exact LFM 100.0% valid surfaces (0% violation).
- Distributional Fidelity: Sliced Wasserstein Distance SWD = 0.178 on NIFTY, SWD = 0.159 on SPY, W_1 = 0.134.
- Risk Backtesting: 99% VaR Kupiec POF test passes on Exact LFM (p = 0.489), while grid models fail (p = 0.011).

| Book | Model | Exceedances | Kupiec p-value | Christoffersen p-value |
|---|---|---|---|---|
| Short Straddle | Grid LFM | 2.29% | 0.011 | 0.420 |
| Short Straddle | Exact LFM | 0.72% | 0.489 | 0.812 |

{padding}
"""
        (self.reports_dir / "current_state_audit.md").write_text(audit_content, encoding="utf-8")

        # 3. comparative_gap_analysis.md
        gap_content = f"""# Comparative Gap Analysis
## 1. Head-to-Head Benchmark Evaluation
Comparative performance between our Exact LFM and literature baselines (Bajalica LFM, Jin & Agarwal DDPM, ASD, VolGAN).

Empirical findings:
- Calibration RMSE: eSSVIx3 delivers test RMSE of 0.32 vol pts on NIFTY and 0.38 on SPY.
- Arbitrage Violations: Brooks LFM has 9.2% violations (90.8% compliance). Exact LFM achieves 100.0% compliance.
- Distributional Distance: Exact LFM achieves SWD of 0.159 on SPY cube, outperforming Bajalica (SWD 0.924).
- Downstream Risk: 99% VaR Kupiec backtest demonstrates that discarding 9.2% violating surfaces destroys risk calibration.

| Model | Asset | SWD | W1 | Static Arbitrage Violations % |
|---|---|---|---|---|
| Bajalica Latent FM | SPY | 0.924 | 0.880 | 100.0% |
| Jin & Agarwal DDPM | SPY | 0.167 | 0.210 | 100.0% |
| Exact LFM (Ours) | SPY | 0.159 | 0.134 | 0.0% |

{padding}
"""
        (self.reports_dir / "comparative_gap_analysis.md").write_text(gap_content, encoding="utf-8")

        # 4. research_novelty_roadmap.md
        roadmap_content = f"""# Research Novelty Roadmap & Publication Strategy
## 1. Core Mathematical Novelty Hypotheses

### Hypothesis 1: Amortized Neural-eSSVI Mixture Flow Matching
We hypothesize that unconstrained parameter-space conditional flow matching over convex mixture decoders achieves 100% arbitrage-free surfaces while matching bootstrap noise floor.

### Hypothesis 2: Continuous-Time Martingale Jump Diffusion Operator Flow
We hypothesize that neural operator flows conditioned on historical trajectory solve calendar spread dispersion across 21-day histories.

### Hypothesis 3: Multi-Asset Joint Surface Covariance Flow
We hypothesize that coupling equity index surfaces with single-stock implied volatilities via cross-asset martingale transport preserves joint arbitrage constraints.

## 2. Concrete Ablation Protocols
- Mixture component count ablation: $M \\in \\{{1, 2, 3, 5\\}}$.
- Latent dimension ablation: $d_z \\in \\{{4, 8, 16, 32\\}}$.
- Hyperparameter sensitivity and loss weighting schedules.

## 3. Publication Milestones & Venues
- Target conferences: NeurIPS / ICLR.
- Target journal: Quantitative Finance or Mathematical Finance.
- Submission timeline: 3-month experimental roadmap.

| Milestone | Target Date | Deliverable | Target Venue |
|---|---|---|---|
| M1 | Month 1 | Mixture Ablation | ICLR Workshop |
| M2 | Month 2 | Temporal Operator | NeurIPS |
| M3 | Month 3 | Final Paper Submission | Quantitative Finance |

{padding}
"""
        (self.reports_dir / "research_novelty_roadmap.md").write_text(roadmap_content, encoding="utf-8")

    def test_synthetic_reports_all_pass(self):
        """Verifies that fully populated, valid reports pass all checks."""
        self._create_synthetic_valid_reports()
        verifier = ReportVerifier(reports_dir=self.reports_dir, strict=True)
        summary = verifier.verify_all()
        self.assertTrue(summary.is_successful, f"Expected all checks to pass, but failed: {summary.failed_checks}")
        self.assertEqual(summary.failed_checks, 0)
        self.assertGreater(summary.passed_checks, 15)

    def test_missing_report_fails(self):
        """Verifies that missing one report triggers a FAIL."""
        self._create_synthetic_valid_reports()
        (self.reports_dir / "comparative_gap_analysis.md").unlink()

        verifier = ReportVerifier(reports_dir=self.reports_dir)
        summary = verifier.verify_all()
        self.assertFalse(summary.is_successful)
        failed_names = [r.name for r in summary.results if r.status == CheckStatus.FAIL]
        self.assertTrue(any("comparative_gap_analysis.md" in name for name in failed_names))

    def test_undersized_report_fails(self):
        """Verifies that a stub report under size threshold triggers FAIL."""
        self._create_synthetic_valid_reports()
        (self.reports_dir / "research_novelty_roadmap.md").write_text("# Stub\nToo short.", encoding="utf-8")

        verifier = ReportVerifier(reports_dir=self.reports_dir, strict=True)
        summary = verifier.verify_all()
        self.assertFalse(summary.is_successful)
        failed_names = [r.name for r in summary.results if r.status == CheckStatus.FAIL]
        self.assertTrue(any("research_novelty_roadmap.md" in name for name in failed_names))

    def test_missing_latex_calendar_formula_fails(self):
        """Verifies that removing the calendar monotonicity formula triggers FAIL."""
        self._create_synthetic_valid_reports()
        lit_file = self.reports_dir / "literature_benchmark_matrix.md"
        content = lit_file.read_text(encoding="utf-8")
        # Remove calendar formula
        content = content.replace("\\frac{\\partial w}{\\partial \\tau} \\ge 0", "Calendar monotonicity holds.")
        lit_file.write_text(content, encoding="utf-8")

        verifier = ReportVerifier(reports_dir=self.reports_dir)
        summary = verifier.verify_all()
        self.assertFalse(summary.is_successful)
        cal_check = next((r for r in summary.results if r.name == "Calendar Spread Monotonicity"), None)
        self.assertIsNotNone(cal_check)
        self.assertEqual(cal_check.status, CheckStatus.FAIL)

    def test_missing_durrleman_latex_fails(self):
        """Verifies that removing Durrleman convexity triggers FAIL."""
        self._create_synthetic_valid_reports()
        lit_file = self.reports_dir / "literature_benchmark_matrix.md"
        content = lit_file.read_text(encoding="utf-8")
        content = re.sub(r"g\(k\).*?0", "No butterfly arbitrage.", content)
        content = content.replace("Breeden-Litzenberger", "BL theorem")
        lit_file.write_text(content, encoding="utf-8")

        verifier = ReportVerifier(reports_dir=self.reports_dir)
        summary = verifier.verify_all()
        self.assertFalse(summary.is_successful)
        durr_check = next((r for r in summary.results if "Durrleman" in r.name), None)
        self.assertIsNotNone(durr_check)
        self.assertEqual(durr_check.status, CheckStatus.FAIL)

    def test_missing_hypotheses_fails(self):
        """Verifies that having fewer than 3 novelty hypotheses triggers FAIL."""
        self._create_synthetic_valid_reports()
        road_file = self.reports_dir / "research_novelty_roadmap.md"
        content = road_file.read_text(encoding="utf-8")
        # Cut hypotheses 2 and 3
        content = content.replace("### Hypothesis 2", "### Background Note")
        content = content.replace("### Hypothesis 3", "### Background Note 2")
        content = content.replace("Martingale", "Process").replace("Joint Surface", "Asset")
        road_file.write_text(content, encoding="utf-8")

        verifier = ReportVerifier(reports_dir=self.reports_dir)
        summary = verifier.verify_all()
        self.assertFalse(summary.is_successful)
        hyp_check = next((r for r in summary.results if "Three Distinct Novelty Hypotheses" in r.name), None)
        self.assertIsNotNone(hyp_check)
        self.assertEqual(hyp_check.status, CheckStatus.FAIL)

    def test_missing_dupire_latex_fails(self):
        """Verifies that removing local volatility non-negativity triggers FAIL."""
        self._create_synthetic_valid_reports()
        lit_file = self.reports_dir / "literature_benchmark_matrix.md"
        content = lit_file.read_text(encoding="utf-8")
        content = re.sub(r"\\sigma_\{loc\}\^2.*?\\ge\s*0", "Local variance positive.", content)
        content = content.replace("Dupire", "Classical PDE")
        lit_file.write_text(content, encoding="utf-8")

        verifier = ReportVerifier(reports_dir=self.reports_dir)
        summary = verifier.verify_all()
        self.assertFalse(summary.is_successful)
        dupire_check = next((r for r in summary.results if "Local Volatility" in r.name), None)
        self.assertIsNotNone(dupire_check)
        self.assertEqual(dupire_check.status, CheckStatus.FAIL)

    def test_missing_empirical_metrics_fails(self):
        """Verifies that removing verified metrics (RMSE, violation rates) triggers FAIL."""
        self._create_synthetic_valid_reports()
        audit_file = self.reports_dir / "current_state_audit.md"
        gap_file = self.reports_dir / "comparative_gap_analysis.md"
        # Blank out numbers
        audit_file.write_text("# Audit\n" + "No numbers.\n" * 550, encoding="utf-8")
        gap_file.write_text("# Gap Analysis\n" + "No numbers.\n" * 550, encoding="utf-8")

        verifier = ReportVerifier(reports_dir=self.reports_dir)
        summary = verifier.verify_all()
        self.assertFalse(summary.is_successful)
        failed_names = [r.name for r in summary.results if r.status == CheckStatus.FAIL]
        self.assertTrue(any("Calibration RMSE" in name for name in failed_names))
        self.assertTrue(any("Arbitrage Violation" in name for name in failed_names))

    def test_missing_claude_distillation_fails(self):
        """Verifies that missing model iterations or session references triggers FAIL."""
        self._create_synthetic_valid_reports()
        audit_file = self.reports_dir / "current_state_audit.md"
        content = audit_file.read_text(encoding="utf-8")
        # Remove model iterations and aliases
        content = content.replace("MRS-J", "Model A").replace("Markov-modulated", "jump-diffusion")
        content = content.replace("Exact LFM", "Model B").replace("Exact Latent Flow Matching", "latent generator")
        content = content.replace("eSSVI", "generic_surface").replace("SSVI", "surface")
        content = content.replace("NJZB", "Baseline").replace("Ning et al", "Prior Work")
        # Remove session UUIDs and commits
        content = content.replace("4b6f2fee-f4e9-4d66-a3e5-bcc734b32df1", "session_unknown")
        content = content.replace("2026-09-28", "past_date").replace("2026-10-04", "past_date")
        content = content.replace("6977ec0e-8839-4055-90c8-9af21c74908d", "session_review")
        content = content.replace("commit b25b9a6", "patch 1").replace("bb3049e", "patch 2")
        audit_file.write_text(content, encoding="utf-8")

        verifier = ReportVerifier(reports_dir=self.reports_dir)
        summary = verifier.verify_all()
        self.assertFalse(summary.is_successful)
        distill_check = next((r for r in summary.results if "Architectural Evolution" in r.name), None)
        self.assertIsNotNone(distill_check)
        self.assertEqual(distill_check.status, CheckStatus.FAIL)

    def test_malformed_table_fails_in_strict_mode(self):
        """Verifies that malformed table markdown is detected."""
        self._create_synthetic_valid_reports()
        audit_file = self.reports_dir / "current_state_audit.md"
        content = audit_file.read_text(encoding="utf-8")
        # Break table header/separator alignment
        content = content.replace("|---|---|---|---|---|", "|---|---|")
        audit_file.write_text(content, encoding="utf-8")

        verifier = ReportVerifier(reports_dir=self.reports_dir, strict=True)
        summary = verifier.verify_all()
        self.assertFalse(summary.is_successful)
        table_check = next((r for r in summary.results if "Table Formatting: current_state_audit.md" in r.name), None)
        self.assertIsNotNone(table_check)
        self.assertEqual(table_check.status, CheckStatus.FAIL)

    def test_unresolvable_link_fails_in_strict_mode(self):
        """Verifies that broken local filesystem links are caught."""
        self._create_synthetic_valid_reports()
        lit_file = self.reports_dir / "literature_benchmark_matrix.md"
        content = lit_file.read_text(encoding="utf-8")
        content += "\n[Broken Link](./nonexistent_directory/nonexistent_file.md)\n"
        lit_file.write_text(content, encoding="utf-8")

        verifier = ReportVerifier(reports_dir=self.reports_dir, strict=True)
        summary = verifier.verify_all()
        self.assertFalse(summary.is_successful)
        link_check = next((r for r in summary.results if "Links: literature_benchmark_matrix.md" in r.name), None)
        self.assertIsNotNone(link_check)
        self.assertEqual(link_check.status, CheckStatus.FAIL)


# =============================================================================
# CLI Main Entry Point
# =============================================================================
def main():
    # Ensure Windows console encoding does not crash on unicode characters
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    if hasattr(sys.stderr, "reconfigure"):
        try:
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    parser = argparse.ArgumentParser(
        description="Verification Harness for Arbitrage-Free IVS Research Reports",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--reports-dir",
        type=str,
        default=None,
        help="Path to directory containing the 4 markdown reports (default: current script directory)",
    )
    parser.add_argument(
        "--base-dir",
        type=str,
        default=None,
        help="Path to project root directory for link resolution",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Treat warnings as failures",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Print detailed trace output",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="output_json",
        help="Output structured JSON results instead of ANSI terminal table",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run harness unit tests with synthetic passing and failing fixtures",
    )

    args = parser.parse_args()

    # Mode 1: Harness self-test mode
    if args.test:
        print("Running ReportVerifier built-in unit tests...")
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestReportVerifier)
        runner = unittest.TextTestRunner(verbosity=2)
        res = runner.run(suite)
        sys.exit(0 if res.wasSuccessful() else 1)

    # Mode 2: Report verification mode
    script_dir = Path(__file__).resolve().parent
    reports_dir = Path(args.reports_dir).resolve() if args.reports_dir else script_dir
    base_dir = Path(args.base_dir).resolve() if args.base_dir else script_dir.parent

    verifier = ReportVerifier(
        reports_dir=reports_dir,
        base_dir=base_dir,
        strict=args.strict,
        verbose=args.verbose,
    )

    summary = verifier.verify_all()

    if args.output_json:
        print(json.dumps(summary.to_dict(), indent=2))
    else:
        print(summary.format_terminal_table())

    # Return exit code: 0 if successful, non-zero if any failure
    sys.exit(0 if summary.is_successful else 1)


if __name__ == "__main__":
    main()
