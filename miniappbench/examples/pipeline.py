"""
Complete pipeline script: Generate code -> Compile -> Evaluate

This script integrates all steps:
1. Code generation (using LLM API)
2. Compilation (assemble and validate source code into deployable artifacts)
3. Evaluation (using agent-based evaluation)

In the compilation stage, the generated source code is assembled and validated into a deployable artifact.
All artifacts must be self-contained and runnable in a browser without external build tools, network access,
or server-side dependencies. To ensure fair comparison, we run them in a standardized Chromium (Playwright)
sandbox with fixed runtime conditions and strict isolation, evaluating each artifact independently.
"""

import argparse
import concurrent.futures
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple

try:
    from dotenv import load_dotenv
    env_paths = [
        Path(__file__).resolve().parent / ".env",
        Path(__file__).resolve().parent.parent.parent / ".env",
    ]
    for env_path in env_paths:
        if env_path.exists():
            load_dotenv(env_path)
            break
except ImportError:
    pass

BASE_DIR = Path(__file__).resolve().parent.parent.parent
MINIAPPBENCH_DIR = BASE_DIR / "miniappbench"
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(MINIAPPBENCH_DIR))

try:
    import importlib.util
    
    gen_proj_path = BASE_DIR / "miniappbench" / "examples" / "scripts" / "generate_project.py"
    if not gen_proj_path.exists():
        rel_path = gen_proj_path.relative_to(BASE_DIR) if gen_proj_path.is_relative_to(BASE_DIR) else gen_proj_path
        raise ImportError(f"generate_project.py not found at {rel_path}")
    spec = importlib.util.spec_from_file_location("generate_project", gen_proj_path)
    gen_proj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen_proj)
    read_queries_from_source = gen_proj.read_queries_from_source
    _generate_project = gen_proj.generate_project
    DEFAULT_MODEL = gen_proj.DEFAULT_MODEL
    DEFAULT_MAX_TOKENS = gen_proj.DEFAULT_MAX_TOKENS
    
    build_path = BASE_DIR / "miniappbench" / "examples" / "scripts" / "build_from_ai_output.py"
    if not build_path.exists():
        rel_path = build_path.relative_to(BASE_DIR) if build_path.is_relative_to(BASE_DIR) else build_path
        raise ImportError(f"build_from_ai_output.py not found at {rel_path}")
    spec = importlib.util.spec_from_file_location("build_from_ai_output", build_path)
    build_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build_mod)
    parse_blocks = build_mod.parse_blocks
    extract_project_info = build_mod.extract_project_info
    
    extract_html_path = BASE_DIR / "miniappbench" / "examples" / "scripts" / "extract_html_js.py"
    if not extract_html_path.exists():
        rel_path = extract_html_path.relative_to(BASE_DIR) if extract_html_path.is_relative_to(BASE_DIR) else extract_html_path
        raise ImportError(f"extract_html_js.py not found at {rel_path}")
    spec = importlib.util.spec_from_file_location("extract_html_js", extract_html_path)
    extract_html_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(extract_html_mod)
    extract_last_html_block = extract_html_mod.extract_last_html_block
    
    agent_eval_path = BASE_DIR / "miniappbench" / "examples" / "scripts" / "agent_eval.py"
    if not agent_eval_path.exists():
        rel_path = agent_eval_path.relative_to(BASE_DIR) if agent_eval_path.is_relative_to(BASE_DIR) else agent_eval_path
        raise ImportError(f"agent_eval.py not found at {rel_path}")
    spec = importlib.util.spec_from_file_location("agent_eval", agent_eval_path)
    agent_eval_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(agent_eval_mod)
    run_evaluation = agent_eval_mod.run_evaluation
    read_code_from_output = agent_eval_mod.read_code_from_output
        
except ImportError as e:
    print(f"Error: Failed to import required modules: {e}", file=sys.stderr)
    print(f"BASE_DIR: {BASE_DIR}", file=sys.stderr)
    print("Make sure you're running from the miniappbench directory", file=sys.stderr)
    sys.exit(1)

try:
    from aworld.config.conf import AgentConfig, TaskConfig
    from aworld.core.agent.base import Agent
    from aworld.core.task import Task
    from aworld.runner import Runners
    AWORLD_AVAILABLE = True
except ImportError as e:
    AWORLD_AVAILABLE = False
    print("Warning: aworld module not available, evaluation will be unavailable", file=sys.stderr)
    print(f"  Import error: {e}", file=sys.stderr)

DEFAULT_QUERY_FILE = BASE_DIR / "data" / "query.json"
DEFAULT_OUTPUT_DIR = BASE_DIR / "generated_miniapps" / "output"
DEFAULT_RAW_WEB_DIR = BASE_DIR / "generated_miniapps" / "raw_web"
DEFAULT_LOG_DIR = BASE_DIR / "generated_miniapps" / "logs"
DEFAULT_RESULTS_DIR = BASE_DIR / "generated_miniapps" / "scores"


def setup_logging(log_file: Optional[Path] = None):
    """Setup logging configuration."""
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)


def get_llm_config(stage: str) -> Dict[str, str]:
    """Get LLM configuration for a specific stage (generation or evaluation)."""
    prefix = "GEN_" if stage == "generation" else "EVAL_"
    return {
        "base_url": os.getenv(f"{prefix}LLM_BASE_URL", os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")),
        "api_key": os.getenv(f"{prefix}LLM_API_KEY", os.getenv("LLM_API_KEY", None)),
        "model_name": os.getenv(f"{prefix}LLM_MODEL_NAME", os.getenv("LLM_MODEL_NAME", DEFAULT_MODEL)),
    }


def step_generate_code(
    query_file: Path,
    index: int,
    model: str,
    max_tokens: Optional[int],
    html_mode: bool,
    output_file: Path,
    log_file: Optional[Path] = None
) -> bool:
    """
    Step 1: Generate code using LLM API.
    
    Returns:
        True if successful, False otherwise
    """
    print("\n" + "="*60)
    print(f"[Step 1/3] Generating code (index: {index})")
    print("="*60)
    
    try:
        gen_config = get_llm_config("generation")
        if model != DEFAULT_MODEL:
            gen_config["model_name"] = model
        
        original_env = {}
        for key, value in [
            ("LLM_BASE_URL", gen_config["base_url"]),
            ("LLM_API_KEY", gen_config["api_key"]),
            ("LLM_MODEL_NAME", gen_config["model_name"]),
        ]:
            original_env[key] = os.environ.get(key)
            if value:
                os.environ[key] = value
        
        print(f"Using Generation LLM: {gen_config['model_name']}")
        print(f"  Base URL: {gen_config['base_url']}")
        
        queries = read_queries_from_source(query_file)
        # External index is 1-indexed; convert to internal 0-indexed
        if index < 1 or index > len(queries):
            print(f"Error: Index {index} out of range (1-{len(queries)})", file=sys.stderr)
            return False
        
        query = queries[index - 1]
        print(f"Query: {query[:100]}..." if len(query) > 100 else f"Query: {query}")
        
        try:
            output_content = _generate_project(
                query=query,
                model=gen_config["model_name"],
                max_tokens=max_tokens,
                html_mode=html_mode
            )
            
            output_file.parent.mkdir(parents=True, exist_ok=True)
            output_file.write_text(output_content, encoding='utf-8')
            print(f"✓ Code generated successfully: {output_file}")
            return True
        finally:
            for key, value in original_env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
        
    except Exception as e:
        print(f"✗ Code generation failed: {e}", file=sys.stderr)
        if log_file:
            logging.error(f"Code generation error: {e}", exc_info=True)
        return False


def step_compile(
    input_file: Path,
    output_dir: Path,
    html_mode: bool,
    log_file: Optional[Path] = None
) -> Optional[Path]:
    """Step 2: Compile generated code into deployable artifacts."""
    print("\n" + "="*60)
    print(f"[Step 2/3] Compiling code ({'HTML' if html_mode else 'React'} mode)")
    print("="*60)
    
    try:
        if not input_file.exists():
            print(f"Error: Input file does not exist: {input_file}", file=sys.stderr)
            return None
        
        content = input_file.read_text(encoding='utf-8')
        
        if html_mode:
            html_content = extract_last_html_block(content)
            if not html_content:
                print("Error: No HTML block found in output", file=sys.stderr)
                return None
            
            output_dir.mkdir(parents=True, exist_ok=True)
            html_file = output_dir / "index.html"
            html_file.write_text(html_content, encoding='utf-8')
            print(f"✓ HTML compiled: {html_file}")
            return output_dir
        else:
            if output_dir.exists():
                shutil.rmtree(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            
            project_info = extract_project_info(content)
            if project_info:
                info_file = output_dir / 'PROJECT_INFO.md'
                info_file.write_text(project_info, encoding='utf-8')
                print(f"✓ Project info compiled: {info_file}")
            
            created = []
            for rel_path, file_content in parse_blocks(content):
                if rel_path.startswith('template/'):
                    rel_path = rel_path[len('template/'):]
                elif rel_path.startswith('template\\'):
                    rel_path = rel_path[len('template\\'):]
                
                rel_path = rel_path.replace('\\', '/').strip()
                
                # Skip URLs (http://, https://, file://, etc.)
                if rel_path.startswith(('http://', 'https://', 'file://')):
                    continue
                
                # Skip numbered list items or titles (e.g., "1. Setup & Run:", "2. Usage:")
                if re.match(r'^\d+\.\s+.*:', rel_path):
                    continue
                
                if not rel_path or rel_path in ('.', './'):
                    continue
                if rel_path.endswith('/'):
                    rel_path = rel_path.rstrip('/')
                if not rel_path:
                    continue
                
                target = output_dir / rel_path
                if target.is_dir():
                    continue
                
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(file_content, encoding='utf-8')
                created.append(str(target))
            
            if not created:
                print("Error: No files compiled", file=sys.stderr)
                return None
            
            print(f"✓ Files compiled ({len(created)} files):")
            for p in created[:5]:
                print(f"  - {p}")
            if len(created) > 5:
                print(f"  ... and {len(created) - 5} more")
            
            return output_dir
            
    except Exception as e:
        print(f"✗ Compilation failed: {e}", file=sys.stderr)
        if log_file:
            logging.error(f"Compilation error: {e}", exc_info=True)
        return None


def step_evaluate(
    query_file: Path,
    index: int,
    project_dir: Path,
    output_file: Path,
    html_mode: bool,
    code_only: bool,
    enable_code: bool,
    rubric: Optional[str] = None,
    log_file: Optional[Path] = None,
    port: int = 3000
) -> Optional[Dict[str, Any]]:
    """Step 3: Evaluate the generated project."""
    print("\n" + "="*60)
    print(f"[Step 3/3] Evaluating project")
    print("="*60)
    
    if not AWORLD_AVAILABLE:
        print("Error: aworld module not available, cannot run evaluation", file=sys.stderr)
        return None
    
    try:
        queries = read_queries_from_source(query_file)
        # External index is 1-indexed; convert to internal 0-indexed when accessing lists
        if isinstance(queries, list) and len(queries) >= index:
            user_query = queries[index - 1]
        else:
            data = json.loads(query_file.read_text(encoding='utf-8'))
            if isinstance(data, list) and len(data) >= index:
                item = data[index - 1]
                user_query = item.get("query", "")
                if not rubric:
                    rubric = item.get("rubric", "")
            else:
                print(f"Error: Cannot read query at index {index}", file=sys.stderr)
                return None
        
        html_url = None
        server_process = None
        if not code_only:
            if html_mode:
                # HTML mode: use file:// URL
                html_file = project_dir / "index.html"
                if html_file.exists():
                    html_url = html_file.resolve().as_uri()
                else:
                    print("Warning: No index.html found, using code-only mode", file=sys.stderr)
                    code_only = True
            else:
                # React mode: check if it's a React project and start dev server
                package_json = project_dir / "package.json"
                if package_json.exists():
                    # React project: start dev server
                    print(f"Starting React dev server on port {port}...")
                    try:
                        # Check if node_modules exists, install dependencies if needed
                        node_modules = project_dir / "node_modules"
                        if not node_modules.exists():
                            print("Installing dependencies...")
                            install_result = subprocess.run(
                                ["npm", "install"],
                                cwd=str(project_dir),
                                stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE,
                                text=True,
                                timeout=300
                            )
                            if install_result.returncode != 0:
                                print(f"Warning: npm install failed: {install_result.stderr}", file=sys.stderr)
                        
                        # Try to start vite preview (for built projects) or vite dev
                        # First check if dist/ exists (built project)
                        dist_dir = project_dir / "dist"
                        if dist_dir.exists():
                            # Use vite preview for built projects
                            server_process = subprocess.Popen(
                                ["npm", "run", "preview", "--", "--port", str(port), "--host"],
                                cwd=str(project_dir),
                                stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE,
                                text=True
                            )
                        else:
                            # Use vite dev for development
                            server_process = subprocess.Popen(
                                ["npm", "run", "dev", "--", "--port", str(port), "--host"],
                                cwd=str(project_dir),
                                stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE,
                                text=True
                            )
                        
                        # Wait for server to start (check if port is listening)
                        import socket
                        max_wait = 30
                        for i in range(max_wait):
                            time.sleep(1)
                            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                            result = sock.connect_ex(('localhost', port))
                            sock.close()
                            if result == 0:
                                html_url = f"http://localhost:{port}"
                                print(f"✓ React dev server started: {html_url}")
                                break
                            if server_process.poll() is not None:
                                # Server process exited
                                stdout, stderr = server_process.communicate()
                                print(f"Error: Server failed to start:\n{stderr}", file=sys.stderr)
                                server_process = None
                                break
                        else:
                            print(f"Warning: Server may not be ready after {max_wait} seconds", file=sys.stderr)
                            html_url = f"http://localhost:{port}"  # Try anyway
                    except Exception as e:
                        print(f"Error starting dev server: {e}", file=sys.stderr)
                        print("Falling back to file:// URL", file=sys.stderr)
                        html_file = project_dir / "index.html"
                        if html_file.exists():
                            html_url = html_file.resolve().as_uri()
                        else:
                            code_only = True
                else:
                    # No package.json: treat as HTML file
                    html_file = project_dir / "index.html"
                    if html_file.exists():
                        html_url = html_file.resolve().as_uri()
                    else:
                        print("Warning: No index.html or package.json found, using code-only mode", file=sys.stderr)
                        code_only = True
        
        code_snippet = ""
        if enable_code or code_only:
            code_snippet = read_code_from_output(output_file)
            if code_only and not code_snippet:
                print("Error: Code-only mode requires code snippet, but extraction failed", file=sys.stderr)
                return None
        
        eval_config = get_llm_config("evaluation")
        
        original_env = {}
        for key, value in [
            ("LLM_BASE_URL", eval_config["base_url"]),
            ("LLM_API_KEY", eval_config["api_key"]),
            ("LLM_MODEL_NAME", eval_config["model_name"]),
        ]:
            original_env[key] = os.environ.get(key)
            if value:
                os.environ[key] = value
        
        print(f"Using Evaluation LLM: {eval_config['model_name']}")
        print(f"  Base URL: {eval_config['base_url']}")
        
        try:
            print(f"Query: {user_query[:100]}..." if len(user_query) > 100 else f"Query: {user_query}")
            if html_url:
                print(f"URL: {html_url}")
            if code_snippet:
                print(f"Code snippet: {len(code_snippet)} characters")
            
            result = run_evaluation(
                user_query=user_query,
                html_url=html_url,
                code_snippet=code_snippet,
                enable_code=enable_code,
                rubric=rubric,
                code_only=code_only
            )
        finally:
            # Clean up server process
            if server_process:
                try:
                    print("Stopping dev server...")
                    server_process.terminate()
                    try:
                        server_process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        server_process.kill()
                except Exception as e:
                    print(f"Warning: Error stopping server: {e}", file=sys.stderr)
            
            # Restore environment variables
            for key, value in original_env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
        
        if result.get("success"):
            eval_result = result.get("result", {})
            print("\n" + "="*60)
            print("Evaluation Result:")
            print("="*60)
            print(json.dumps(eval_result, indent=2, ensure_ascii=False))
            print("="*60)
            
            if log_file:
                result_file = log_file.parent / f"evaluation_result_{index}.json"
                result_file.write_text(
                    json.dumps(eval_result, indent=2, ensure_ascii=False),
                    encoding='utf-8'
                )
                print(f"\n✓ Result saved: {result_file}")
            
            return eval_result
        else:
            print(f"✗ Evaluation failed: {result.get('error', 'Unknown error')}", file=sys.stderr)
            return None
            
    except Exception as e:
        print(f"✗ Evaluation failed: {e}", file=sys.stderr)
        if log_file:
            logging.error(f"Evaluation error: {e}", exc_info=True)
        import traceback
        traceback.print_exc()
        return None


def parse_batch_indices(batch_str: str, max_index: int) -> List[int]:
    """Parse batch index string like '1-5' or '1,2,3' into list of 1-indexed indices."""
    indices = set()
    for part in batch_str.split(','):
        part = part.strip()
        if '-' in part:
            start, end = part.split('-', 1)
            start_idx, end_idx = int(start.strip()), int(end.strip())
            if start_idx > end_idx:
                start_idx, end_idx = end_idx, start_idx
            indices.update(range(start_idx, end_idx + 1))
        else:
            indices.add(int(part.strip()))
    # Keep only valid external indices in [1, max_index]
    return sorted([i for i in indices if 1 <= i <= max_index])


def _process_one_index(
    *,
    current_index: int,
    position: int,
    total: int,
    query_file: Path,
    model: str,
    max_tokens: Optional[int],
    html_mode: bool,
    output_dir: Path,
    raw_web_dir: Path,
    skip_generate: bool,
    skip_compile: bool,
    skip_eval: bool,
    code_only: bool,
    enable_code: bool,
    log_file_template: Optional[Path],
    port_base: int,
) -> Tuple[int, Optional[Dict[str, Any]]]:
    """
    Process a single query index end-to-end.
    Returns (current_index, eval_result_or_none).
    """
    print(f"\n{'#'*60}")
    print(f"# Processing index {current_index} ({position+1}/{total})")
    print(f"{'#'*60}")

    # Prepare paths
    query_file_stem = query_file.stem
    raw_output_file = raw_web_dir / f"{query_file_stem}_{current_index}_output.txt"

    if html_mode:
        project_dir = output_dir / f"html_{current_index}"
    else:
        project_dir = output_dir / f"react_{current_index}"

    log_file = None
    if log_file_template:
        log_file = log_file_template.parent / f"{log_file_template.stem}_{current_index}.log"

    # Step 1: generate
    if not skip_generate:
        success = step_generate_code(
            query_file=query_file,
            index=current_index,
            model=model,
            max_tokens=max_tokens,
            html_mode=html_mode,
            output_file=raw_output_file,
            log_file=log_file,
        )
        if not success:
            print(f"✗ Skipping index {current_index} due to generation failure")
            return current_index, None
    elif not raw_output_file.exists():
        print(f"✗ Raw output file not found: {raw_output_file}", file=sys.stderr)
        return current_index, None

    # Step 2: compile
    if not skip_compile:
        compiled_dir = step_compile(
            input_file=raw_output_file,
            output_dir=project_dir,
            html_mode=html_mode,
            log_file=log_file,
        )
        if not compiled_dir:
            print(f"✗ Skipping index {current_index} due to compilation failure")
            return current_index, None
    elif not project_dir.exists():
        print(f"✗ Project directory not found: {project_dir}", file=sys.stderr)
        return current_index, None

    # Step 3: evaluate
    result = None
    if not skip_eval:
        rubric = None
        try:
            data = json.loads(query_file.read_text(encoding="utf-8"))
            # External index is 1-indexed; convert to internal 0-indexed when accessing JSON list
            if isinstance(data, list) and len(data) >= current_index:
                rubric = data[current_index - 1].get("reference", "")
        except Exception:
            pass

        # IMPORTANT: avoid port conflicts in parallel mode by offsetting per position
        port = port_base + position

        result = step_evaluate(
            query_file=query_file,
            index=current_index,
            project_dir=project_dir,
            output_file=raw_output_file,
            html_mode=html_mode,
            code_only=code_only,
            enable_code=enable_code,
            rubric=rubric,
            log_file=log_file,
            port=port,
        )

        if result:
            result["index"] = current_index

    print(f"\n✓ Index {current_index} completed")
    return current_index, result


def main():
    parser = argparse.ArgumentParser(
        description='Complete pipeline: Generate -> Compile -> Evaluate',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples (indices are 1-indexed):
  # Single evaluation
  python -m examples.pipeline --query-file data/query_validation_100.json --index 1

  # HTML mode
  python -m examples.pipeline --query-file data/query_validation_100.json --index 1 --html

  # Batch evaluation
  python -m examples.pipeline --query-file data/query_validation_100.json --batch "1-5"

  # Code-only evaluation
  python -m examples.pipeline --query-file data/query_validation_100.json --index 1 --code-only

  # Skip evaluation
  python -m examples.pipeline --query-file data/query_validation_100.json --index 1 --skip-eval

  # Parallel batch processing
  python -m examples.pipeline --query-file data/query_validation_100.json --batch "1-5" --parallel --concurrency 5
        """
    )
    
    parser.add_argument(
        '--query-file',
        type=Path,
        default=DEFAULT_QUERY_FILE,
        help=f'Query file path (CSV or JSON, default: {DEFAULT_QUERY_FILE}). '
             f'Relative paths are resolved relative to project root if not found in current directory.'
    )
    parser.add_argument(
        '--index',
        type=int,
        help='Query index (1-indexed, mutually exclusive with --batch)'
    )
    parser.add_argument(
        '--batch',
        type=str,
        help='Batch indices (1-indexed, e.g., "1-5" or "1,2,3,4")'
    )
    parser.add_argument(
        '--model',
        type=str,
        default=DEFAULT_MODEL,
        help=f'LLM model name (default: {DEFAULT_MODEL})'
    )
    parser.add_argument(
        '--max-tokens',
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help=f'Maximum tokens (default: {DEFAULT_MAX_TOKENS})'
    )
    parser.add_argument(
        '--html',
        action='store_true',
        help='Generate HTML+JS page (instead of React project)'
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f'Output directory (default: {DEFAULT_OUTPUT_DIR})'
    )
    parser.add_argument(
        '--raw-web-dir',
        type=Path,
        default=DEFAULT_RAW_WEB_DIR,
        help=f'Raw web output directory (default: {DEFAULT_RAW_WEB_DIR})'
    )
    parser.add_argument(
        '--results-dir',
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help=f'Results directory (default: {DEFAULT_RESULTS_DIR})'
    )
    parser.add_argument(
        '--skip-generate',
        action='store_true',
        help='Skip code generation step'
    )
    parser.add_argument(
        '--skip-compile',
        action='store_true',
        help='Skip compilation step'
    )
    parser.add_argument(
        '--skip-eval',
        action='store_true',
        help='Skip evaluation step'
    )
    parser.add_argument(
        '--code-only',
        action='store_true',
        help='Evaluate based on code only (no URL needed)'
    )
    parser.add_argument(
        '--enable-code',
        action='store_true',
        help='Enable code analysis during evaluation'
    )
    parser.add_argument(
        '--log-file',
        type=Path,
        help='Log file path (optional)'
    )
    parser.add_argument(
        '--port',
        type=int,
        default=3000,
        help='Port for React dev server (default: 3000, only used for React projects)'
    )
    parser.add_argument(
        '--parallel',
        action='store_true',
        help='Enable parallel processing for batch indices (uses multiple processes)'
    )
    parser.add_argument(
        '--concurrency',
        type=int,
        default=1,
        help='Max parallel workers when --parallel is enabled (default: 1)'
    )
    
    args = parser.parse_args()
    
    # Resolve query file path: if relative path doesn't exist, try relative to BASE_DIR
    if args.query_file and not args.query_file.is_absolute():
        if not args.query_file.exists():
            # Try relative to BASE_DIR (project root)
            resolved_path = BASE_DIR / args.query_file
            if resolved_path.exists():
                args.query_file = resolved_path
            # If still doesn't exist, keep original (will error later)
    
    if args.batch:
        queries = read_queries_from_source(args.query_file)
        # For external usage, indices are 1-indexed
        max_index = len(queries)
        indices = parse_batch_indices(args.batch, max_index)
        print(f"Batch mode: processing {len(indices)} queries (1-indexed): {indices}")
    elif args.index is not None:
        indices = [args.index]
    else:
        parser.error("Must specify --index or --batch")
    
    setup_logging(args.log_file)
    
    all_results = []
    start_time = time.time()

    # Clamp concurrency
    concurrency = max(1, int(getattr(args, "concurrency", 1)))
    use_parallel = bool(getattr(args, "parallel", False)) and len(indices) > 1 and concurrency > 1

    if use_parallel:
        print(f"Parallel mode enabled: workers={concurrency}, tasks={len(indices)}")
        # Use processes to avoid shared os.environ mutation across tasks
        with concurrent.futures.ProcessPoolExecutor(max_workers=concurrency) as ex:
            futures = []
            for pos, current_index in enumerate(indices):
                futures.append(
                    ex.submit(
                        _process_one_index,
                        current_index=current_index,
                        position=pos,
                        total=len(indices),
                        query_file=args.query_file,
                        model=args.model,
                        max_tokens=args.max_tokens,
                        html_mode=args.html,
                        output_dir=args.output_dir,
                        raw_web_dir=args.raw_web_dir,
                        skip_generate=args.skip_generate,
                        skip_compile=args.skip_compile,
                        skip_eval=args.skip_eval,
                        code_only=args.code_only,
                        enable_code=args.enable_code,
                        log_file_template=args.log_file,
                        port_base=args.port,
                    )
                )

            for fut in concurrent.futures.as_completed(futures):
                current_index, result = fut.result()
                if result:
                    all_results.append(result)
    else:
        for pos, current_index in enumerate(indices):
            _, result = _process_one_index(
                current_index=current_index,
                position=pos,
                total=len(indices),
                query_file=args.query_file,
                model=args.model,
                max_tokens=args.max_tokens,
                html_mode=args.html,
                output_dir=args.output_dir,
                raw_web_dir=args.raw_web_dir,
                skip_generate=args.skip_generate,
                skip_compile=args.skip_compile,
                skip_eval=args.skip_eval,
                code_only=args.code_only,
                enable_code=args.enable_code,
                log_file_template=args.log_file,
                port_base=args.port,
            )
            if result:
                all_results.append(result)
    
    elapsed_time = time.time() - start_time
    print(f"\n{'='*60}")
    print("Pipeline Summary")
    print("="*60)
    print(f"Total indices processed: {len(indices)}")
    print(f"Successful evaluations: {len(all_results)}")
    print(f"Total time: {elapsed_time:.2f} seconds")
    
    if all_results:
        intention_scores = []
        static_scores = []
        dynamic_scores = []
        
        for result in all_results:
            eval_data = result.get("evaluation", result)
            if isinstance(eval_data, dict):
                if "intention" in eval_data and isinstance(eval_data["intention"], dict):
                    intention_scores.append(eval_data["intention"].get("score", 0))
                if "static" in eval_data and isinstance(eval_data["static"], dict):
                    static_scores.append(eval_data["static"].get("score", 0))
                if "dynamic" in eval_data and isinstance(eval_data["dynamic"], dict):
                    dynamic_scores.append(eval_data["dynamic"].get("score", 0))
        
        if intention_scores or static_scores or dynamic_scores:
            print("\nAverage Scores:")
            if intention_scores:
                avg = sum(intention_scores) / len(intention_scores)
                print(f"  Intention: {avg:.3f} (n={len(intention_scores)})")
            if static_scores:
                avg = sum(static_scores) / len(static_scores)
                print(f"  Static: {avg:.3f} (n={len(static_scores)})")
            if dynamic_scores:
                avg = sum(dynamic_scores) / len(dynamic_scores)
                print(f"  Dynamic: {avg:.3f} (n={len(dynamic_scores)})")
        
        summary_file = args.results_dir / f"pipeline_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        summary_file.parent.mkdir(parents=True, exist_ok=True)
        summary_data = {
            "timestamp": datetime.now().isoformat(),
            "indices": indices,
            "successful_count": len(all_results),
            "total_time_seconds": elapsed_time,
            "results": all_results,
            "statistics": {
                "intention_scores": intention_scores,
                "static_scores": static_scores,
                "dynamic_scores": dynamic_scores,
                "avg_intention": sum(intention_scores) / len(intention_scores) if intention_scores else None,
                "avg_static": sum(static_scores) / len(static_scores) if static_scores else None,
                "avg_dynamic": sum(dynamic_scores) / len(dynamic_scores) if dynamic_scores else None,
            }
        }
        summary_file.write_text(
            json.dumps(summary_data, indent=2, ensure_ascii=False),
            encoding='utf-8'
        )
        print(f"\n✓ Summary saved: {summary_file}")
    
    print("="*60)


if __name__ == '__main__':
    main()
