# Copyright (c) 2025 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT
#
# 功能特性:
#   - 崩溃自动检测: 自动识别 SIGSEGV/SIGILL/SIGABRT/SIGFPE/SIGBUS 等信号
#   - 崩溃隔离: 单个子进程运行，崩溃不中断整体流程
#   - 断点续传: 支持崩溃/中断后恢复测试 (--resume)
#   - 超时控制: 单个用例默认 60s (--timeout)
#   - 分类统计: 按 Pass/Fail/Crash/Timeout 分类统计
#   - Markdown 报告: 自动生成测试报告到 ./test_results/
#
# 用法:
#   python3 ut_runner.py ./spine_test                    # 运行全部测试
#   python3 ut_runner.py ./spine_test --resume           # 断点续传
#   python3 ut_runner.py ./spine_test --gtest_filter="*" # 按 filter 运行
#   python3 ut_runner.py ./spine_test --list             # 列举所有用例

"""
GTest Runner - A robust test runner for Google Test with crash detection.

This module provides a test runner that can execute Google Test binaries with
the following features:
- Automatic crash detection and isolation
- Resume capability for interrupted test runs
- Timeout control for individual tests
- Markdown report generation

"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, ClassVar, Dict, List, Optional, Set, Tuple

# Configure module logger
logger = logging.getLogger(__name__)


class TestStatus(Enum):
    """Enumeration of possible test execution statuses.

    Each status has an associated icon and description for display purposes.

    Attributes:
        icon: Unicode emoji icon for visual representation.
        desc: Human-readable description in Chinese.
    """
    PASS = ("✅", "通过")
    FAIL = ("❌", "失败")
    CRASH = ("💥", "崩溃")
    TIMEOUT = ("⏱️", "超时")
    SKIP = ("⏭️", "跳过")
    PENDING = ("⏳", "待运行")

    def __init__(self, icon: str, desc: str) -> None:
        self.icon = icon
        self.desc = desc


@dataclass
class TestCase:
    """Represents a single test case with its execution results.

    Attributes:
        suite: The test suite (fixture) name.
        name: The individual test name.
        status: Execution status of the test.
        duration_ms: Execution time in milliseconds.
        error_msg: Error message if the test failed/crashed.
        return_code: Process return code from test execution.
    """
    suite: str
    name: str
    status: TestStatus = TestStatus.PENDING
    duration_ms: float = 0.0
    error_msg: str = ""
    return_code: int = 0

    @property
    def full_name(self) -> str:
        """Returns the fully qualified test name (suite.name)."""
        return f"{self.suite}.{self.name}"


class GTestError(Exception):
    """Base exception for GTest runner errors."""
    pass


class BinaryNotFoundError(GTestError):
    """Raised when the test binary is not found or not executable."""
    pass


class TestDiscoveryError(GTestError):
    """Raised when test discovery fails."""
    pass


class TestRunner:
    """Runner for Google Test executables with crash detection.

    This class provides a robust test execution environment that:
    - Runs each test in isolation (subprocess)
    - Detects and categorizes crashes by signal type
    - Supports resuming interrupted test runs
    - Generates detailed Markdown reports

    Attributes:
        SIGNAL_MAP: Mapping of negative return codes (signals) to status and descriptions.
        DEFAULT_TIMEOUT: Default timeout in seconds for individual tests.
        LIST_TIMEOUT: Timeout for test discovery operations.

    Example:
        >>> runner = TestRunner("./build/test_binary")
        >>> runner.run("*")
    """

    # Signal to (status, description) mapping
    # Negative return codes indicate signal termination
    SIGNAL_MAP: ClassVar[Dict[int, Tuple[TestStatus, str]]] = {
        -signal.SIGSEGV: (TestStatus.CRASH, "段错误"),
        -signal.SIGILL: (TestStatus.CRASH, "非法指令"),
        -signal.SIGABRT: (TestStatus.CRASH, "断言失败"),
        -signal.SIGFPE: (TestStatus.CRASH, "浮点异常"),
        -signal.SIGBUS: (TestStatus.CRASH, "总线错误"),
        -signal.SIGTERM: (TestStatus.TIMEOUT, "超时终止"),
        -signal.SIGKILL: (TestStatus.TIMEOUT, "强制终止"),
    }

    DEFAULT_TIMEOUT: ClassVar[int] = 60
    LIST_TIMEOUT: ClassVar[int] = 30
    PROGRESS_FILE: ClassVar[str] = ".progress.json"

    def __init__(
        self,
        binary: str,
        outdir: str = "./test_results",
        timeout: int = DEFAULT_TIMEOUT,
        resume: bool = True
    ) -> None:
        """Initialize the test runner.

        Args:
            binary: Path to the GTest executable.
            outdir: Directory for output files (reports, progress).
            timeout: Timeout in seconds for individual tests.
            resume: Whether to enable resume capability.

        Raises:
            BinaryNotFoundError: If the binary doesn't exist or isn't executable.
        """
        self.binary = Path(binary).resolve()
        self._validate_binary()

        self.outdir = Path(outdir)
        self.timeout = timeout
        self.resume = resume

        self.outdir.mkdir(parents=True, exist_ok=True)
        self.progress_file = self.outdir / self.PROGRESS_FILE
        self.results: List[TestCase] = []
        self.stats: Dict[TestStatus, int] = {s: 0 for s in TestStatus}

    def _validate_binary(self) -> None:
        """Validate that the test binary exists and is executable.

        Raises:
            BinaryNotFoundError: If binary is not found or not executable.
        """
        if not self.binary.exists():
            raise BinaryNotFoundError(f"Binary not found: {self.binary}")
        if not os.access(self.binary, os.X_OK):
            raise BinaryNotFoundError(f"Binary not executable: {self.binary}")

    def list_tests(self, filter_: str = "*") -> List[Tuple[str, str]]:
        """Discover available tests from the binary.

        Executes the binary with --gtest_list_tests to get the list of
        available test cases.

        Args:
            filter_: GTest filter pattern (default "*" for all tests).

        Returns:
            List of (suite_name, test_name) tuples.

        Raises:
            TestDiscoveryError: If test discovery fails or times out.
        """
        cmd = [str(self.binary), "--gtest_list_tests", f"--gtest_filter={filter_}"]
        logger.debug("Discovering tests with command: %s", " ".join(cmd))

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.LIST_TIMEOUT,
                errors='ignore'
            )

            if result.returncode != 0:
                error_msg = result.stderr[:200] if result.stderr else "Unknown error"
                raise TestDiscoveryError(f"Test discovery failed: {error_msg}")

            if not result.stdout.strip():
                logger.warning("Test discovery returned empty output")
                return []

            return self._parse_test_list(result.stdout)

        except subprocess.TimeoutExpired as e:
            raise TestDiscoveryError(f"Test discovery timed out after {self.LIST_TIMEOUT}s") from e
        except subprocess.SubprocessError as e:
            raise TestDiscoveryError(f"Failed to execute test binary: {e}") from e

    def _parse_test_list(self, output: str) -> List[Tuple[str, str]]:
        """Parse the output of --gtest_list_tests.

        Handles various output formats from different GTest versions.

        Args:
            output: Raw output from gtest_list_tests.

        Returns:
            List of (suite_name, test_name) tuples.
        """
        tests: List[Tuple[str, str]] = []
        current_suite = ""

        for line in output.split('\n'):
            line = line.rstrip()
            if not line:
                continue

            stripped = line.lstrip()
            indent = len(line) - len(stripped)

            # Suite line: no indent, ends with '.'
            if indent == 0:
                if stripped.endswith('.'):
                    current_suite = stripped[:-1]
                elif '.' not in stripped and not current_suite:
                    current_suite = stripped.rstrip('.')
            # Test name line: has indent
            elif indent > 0 and current_suite:
                test_name = stripped.split(' #')[0].strip()
                tests.append((current_suite, test_name))
            # Single-line format: Suite.TestName
            elif '.' in stripped and ' ' not in stripped and indent == 0:
                parts = stripped.split('.')
                if len(parts) == 2:
                    tests.append((parts[0], parts[1]))

        logger.debug("Discovered %d tests", len(tests))
        return tests

    def load_progress(self) -> Set[str]:
        """Load the set of completed tests from progress file.

        Returns:
            Set of test full names that were completed in previous runs.
        """
        if not self.resume or not self.progress_file.exists():
            return set()

        try:
            with open(self.progress_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                completed = set(data.get("done", []))
                logger.debug("Loaded %d completed tests from progress file", len(completed))
                return completed
        except (json.JSONDecodeError, IOError, OSError) as e:
            logger.warning("Failed to load progress file: %s", e)
            return set()

    def save_progress(self, done: Set[str]) -> None:
        """Save the set of completed tests to progress file.

        Args:
            done: Set of test full names that have been completed.
        """
        try:
            data = {
                "done": sorted(done),  # Sort for deterministic output
                "timestamp": datetime.now().isoformat()
            }
            with open(self.progress_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2)
            logger.debug("Saved progress: %d tests", len(done))
        except (IOError, OSError) as e:
            logger.warning("Failed to save progress: %s", e)

    def run_single_test(self, suite: str, name: str) -> TestCase:
        """Execute a single test case.

        Runs the test in a subprocess and captures the result.
        Automatically detects crashes via signal analysis.

        Args:
            suite: Test suite name.
            name: Test name.

        Returns:
            TestCase object with execution results.
        """
        full_name = f"{suite}.{name}"
        cmd = [str(self.binary), f"--gtest_filter={full_name}", "--gtest_color=no"]
        start_time = datetime.now()

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                errors='ignore'
            )
            duration = (datetime.now() - start_time).total_seconds() * 1000

            # Analyze return code
            if result.returncode == 0:
                return TestCase(suite, name, TestStatus.PASS, duration, "", 0)

            if result.returncode < 0:
                # Negative return code indicates signal termination
                status, signal_desc = self.SIGNAL_MAP.get(
                    result.returncode,
                    (TestStatus.CRASH, f"信号{-result.returncode}")
                )
                output = result.stderr if result.stderr else result.stdout
                error_msg = f"[{signal_desc}] {self._extract_error_message(output)}"
                return TestCase(suite, name, status, duration, error_msg, result.returncode)

            # Positive non-zero return code indicates test failure
            error_msg = self._extract_error_message(result.stderr if result.stderr else result.stdout)
            return TestCase(suite, name, TestStatus.FAIL, duration, error_msg, result.returncode)

        except subprocess.TimeoutExpired:
            return TestCase(
                suite, name, TestStatus.TIMEOUT,
                self.timeout * 1000,
                f"超时 {self.timeout}s",
                -signal.SIGTERM
            )
        except subprocess.SubprocessError as e:
            return TestCase(suite, name, TestStatus.CRASH, 0, str(e), -1)

    def _extract_error_message(self, output: str) -> str:
        """Extract the most relevant error message from test output.

        Searches for keywords that typically indicate errors in GTest output.

        Args:
            output: Test output (stdout or stderr).

        Returns:
            Extracted error message, or last line if no keywords found.
        """
        error_keywords = ["FAILED", "ERROR", "ASSERT", "EXPECT", "Segmentation", "Illegal"]
        lines = output.split('\n')

        for line in lines:
            if any(keyword in line for keyword in error_keywords):
                return line.strip()[:100]

        # Return last non-empty line if no keywords found
        for line in reversed(lines):
            stripped = line.strip()
            if stripped:
                return stripped[:100]

        return "未知错误"

    def run(self, filter_: str = "*") -> None:
        """Run all tests matching the filter.

        Main entry point for test execution. Handles test discovery,
        execution loop, progress tracking, and report generation.

        Args:
            filter_: GTest filter pattern.

        Raises:
            TestDiscoveryError: If no tests are found matching the filter.
        """
        print(f"🚀 测试: {self.binary}")
        print(f"📊 Filter: {filter_}")
        if self.resume:
            print("🔄 断点续传已启用")
        print("-" * 60)

        tests = self.list_tests(filter_)
        if not tests:
            raise TestDiscoveryError("No tests found matching the filter")

        done = self.load_progress()
        pending = [(s, n) for s, n in tests if f"{s}.{n}" not in done]

        print(f"📋 总计: {len(tests)} | 已完成: {len(done)} | 待运行: {len(pending)}")

        if not pending:
            print("✅ 全部完成")
            self._print_summary("0.0s")
            return

        start_time = datetime.now()
        crashed_tests: List[TestCase] = []

        for i, (suite, name) in enumerate(pending, 1):
            full_name = f"{suite}.{name}"
            print(f"[{i}/{len(pending)}] {full_name} ... ", end="", flush=True)

            case = self.run_single_test(suite, name)
            self.results.append(case)
            self.stats[case.status] += 1

            if case.status == TestStatus.CRASH:
                crashed_tests.append(case)

            print(f"{case.status.icon} {case.status.desc} ({case.duration_ms:.0f}ms)")
            if case.error_msg:
                print(f"   📝 {case.error_msg[:80]}")

            done.add(full_name)
            self.save_progress(done)

        elapsed = (datetime.now() - start_time).total_seconds()
        elapsed_str = self._format_duration(elapsed)

        # Clean up progress file on successful completion
        if self.progress_file.exists():
            try:
                self.progress_file.unlink()
            except OSError as e:
                logger.warning("Failed to remove progress file: %s", e)

        report_file = self._generate_report(elapsed_str, crashed_tests)
        self._print_summary(elapsed_str, report_file)

    def _format_duration(self, seconds: float) -> str:
        """Format duration in human-readable format.

        Args:
            seconds: Duration in seconds.

        Returns:
            Formatted string like "1m 30.5s" or "45.2s".
        """
        if seconds >= 60:
            minutes = int(seconds // 60)
            secs = seconds % 60
            return f"{minutes}m {secs:.1f}s"
        return f"{seconds:.1f}s"

    def _generate_report(self, elapsed: str, crashed_tests: List[TestCase]) -> Path:
        """Generate Markdown test report.

        Args:
            elapsed: Formatted duration string.
            crashed_tests: List of tests that crashed.

        Returns:
            Path to the generated report file.
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_file = self.outdir / f"report_{timestamp}.md"

        lines = [
            "# 测试报告",
            "",
            f"- **时间**: {datetime.now():%Y-%m-%d %H:%M:%S}",
            f"- **总耗时**: {elapsed}",
            "",
            "## 统计",
            "",
            "| 状态 | 数量 |",
            "|------|------|",
            f"| ✅ 通过 | {self.stats[TestStatus.PASS]} |",
            f"| ❌ 失败 | {self.stats[TestStatus.FAIL]} |",
            f"| 💥 崩溃 | {self.stats[TestStatus.CRASH]} |",
            f"| ⏱️ 超时 | {self.stats[TestStatus.TIMEOUT]} |",
            ""
        ]

        # Group crashes by type
        if crashed_tests:
            lines.extend(["## 💥 崩溃测试详情", ""])
            crash_types = self._group_crashes_by_type(crashed_tests)

            for crash_type, cases in sorted(crash_types.items()):
                lines.append(f"### {crash_type} ({len(cases)})")
                lines.append("| 测试 | 错误信息 |")
                lines.append("|------|----------|")
                for case in cases:
                    lines.append(f"| {case.full_name} | {case.error_msg[:50]} |")
                lines.append("")

        # Failed tests
        failed_tests = [c for c in self.results if c.status == TestStatus.FAIL]
        if failed_tests:
            lines.extend(["## ❌ 失败测试详情", "", "| 测试 | 错误 |", "|------|------|"])
            for case in failed_tests:
                lines.append(f"| {case.full_name} | {case.error_msg[:50]} |")
            lines.append("")

        report_content = '\n'.join(lines)
        try:
            with open(report_file, 'w', encoding='utf-8') as f:
                f.write(report_content)
            logger.info("Report generated: %s", report_file)
        except (IOError, OSError) as e:
            logger.error("Failed to write report: %s", e)

        return report_file

    def _group_crashes_by_type(self, crashed_tests: List[TestCase]) -> Dict[str, List[TestCase]]:
        """Group crashed tests by crash type.

        Args:
            crashed_tests: List of crashed test cases.

        Returns:
            Dictionary mapping crash type to list of test cases.
        """
        crash_types: Dict[str, List[TestCase]] = {}
        for case in crashed_tests:
            crash_type = "未知"
            for rc, (status, desc) in self.SIGNAL_MAP.items():
                if case.return_code == rc:
                    crash_type = desc
                    break
            crash_types.setdefault(crash_type, []).append(case)
        return crash_types

    def _print_summary(self, elapsed: str = "", report_file: Optional[Path] = None) -> None:
        """Print test execution summary to console.

        Args:
            elapsed: Formatted duration string.
            report_file: Path to the generated report file.
        """
        print("-" * 60)
        print(
            f"✅ 通过: {self.stats[TestStatus.PASS]} | "
            f"❌ 失败: {self.stats[TestStatus.FAIL]} | "
            f"💥 崩溃: {self.stats[TestStatus.CRASH]} | "
            f"⏱️ 超时: {self.stats[TestStatus.TIMEOUT]}"
        )
        if elapsed:
            print(f"⏱️  总运行时间: {elapsed}")
        if report_file:
            print(f"📄 报告: {report_file}")


def setup_logging(verbose: bool = False) -> None:
    """Configure logging for the application.

    Args:
        verbose: Enable debug logging if True.
    """
    level = logging.DEBUG if verbose else logging.WARNING
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%H:%M:%S'
    )


def create_argument_parser() -> argparse.ArgumentParser:
    """Create and configure the argument parser.

    Returns:
        Configured ArgumentParser instance.
    """
    parser = argparse.ArgumentParser(
        prog='ut_runner.py',
        description='GTest Runner - A robust test runner with crash detection',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 运行全部测试
  python3 ut_runner.py ./spine_test

  # 按 filter 运行
  python3 ut_runner.py ./spine_test --gtest_filter="MathTest.*"

  # 断点续传
  python3 ut_runner.py ./spine_test --resume

  # 列举测试
  python3 ut_runner.py ./spine_test --list
        """
    )

    parser.add_argument(
        'binary',
        metavar='BINARY',
        help='Path to the GTest executable'
    )
    parser.add_argument(
        '--gtest_filter',
        default='*',
        help='Test filter pattern (default: "*")'
    )
    parser.add_argument(
        '--output-dir',
        default='./test_results',
        help='Output directory for reports (default: ./test_results)'
    )
    parser.add_argument(
        '--timeout',
        type=int,
        default=TestRunner.DEFAULT_TIMEOUT,
        help=f'Timeout per test in seconds (default: {TestRunner.DEFAULT_TIMEOUT})'
    )
    parser.add_argument(
        '--resume',
        action='store_true',
        help='Resume from previous run'
    )
    parser.add_argument(
        '--list', '-l',
        action='store_true',
        help='List available tests'
    )
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Enable verbose logging'
    )

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Main entry point.

    Args:
        argv: Command line arguments (defaults to sys.argv[1:]).

    Returns:
        Exit code (0 for success, 1 for failures/crashes).
    """
    parser = create_argument_parser()
    args = parser.parse_args(argv)

    setup_logging(args.verbose)

    try:
        runner = TestRunner(
            binary=args.binary,
            outdir=args.output_dir,
            timeout=args.timeout,
            resume=args.resume
        )
    except BinaryNotFoundError as e:
        print(f"❌ 错误: {e}", file=sys.stderr)
        return 1

    try:
        if args.list:
            tests = runner.list_tests(args.gtest_filter)
            print(f"📋 共 {len(tests)} 个测试:")
            for suite, name in sorted(tests):
                print(f"  {suite}.{name}")
            return 0
        else:
            runner.run(args.gtest_filter)
            # Return non-zero if there were crashes
            return 1 if runner.stats[TestStatus.CRASH] > 0 else 0

    except TestDiscoveryError as e:
        print(f"❌ 错误: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n\n⚠️  已中断", file=sys.stderr)
        return 130  # Standard exit code for SIGINT


if __name__ == "__main__":
    sys.exit(main())
