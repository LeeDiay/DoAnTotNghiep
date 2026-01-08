#!/usr/bin/env python3
"""
Pipeline xử lý Java code: Clean → BIN → JSON

Xử lý 1 file Java và tạo ra 1 file JSON output

Yêu cầu:
- Python 3.7+
- joern-parse và joern trong PATH

Sử dụng:
    python3 pipeline.py input.java output.json
    python3 pipeline.py BufferOverflow.java result.json --script graph-for-funcs6.sc
"""

import re
import subprocess
import tempfile
import os
import argparse
from pathlib import Path
import shutil

def remove_java_comments(code):
    """Loại bỏ tất cả các comment trong Java code"""
    if not code or not code.strip():
        return None
    
    # Loại bỏ single-line comments (//) nhưng giữ lại URL
    code = re.sub(r'(?<!:)//.*$', '', code, flags=re.MULTILINE)
    
    # Loại bỏ multi-line comments (/* */)
    code = re.sub(r'/\*.*?\*/', '', code, flags=re.DOTALL)
    
    # Loại bỏ Javadoc comments (/** */)
    code = re.sub(r'/\*\*.*?\*/', '', code, flags=re.DOTALL)
    
    # Loại bỏ các dòng trống liên tiếp
    code = re.sub(r'\n\s*\n', '\n', code)
    
    # Loại bỏ khoảng trắng đầu/cuối
    code = code.strip()
    
    return code if code else None

def create_bin_from_java(java_code, temp_dir):
    """
    Tạo file .bin từ Java code
    Returns: (success, bin_path, error_msg)
    """
    bin_path = temp_dir / "temp_code.bin"
    
    # Tạo file Java tạm
    java_file = temp_dir / "TempCode.java"
    try:
        with open(java_file, 'w', encoding='utf-8') as f:
            f.write(java_code)
        
        # Chạy joern-parse
        cmd = [r"E:\WorkSpace\joern\joern-cli\joern-parse.bat", str(java_file), "-o", str(bin_path)]
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=60
        )
        
        # Xóa file Java tạm
        java_file.unlink(missing_ok=True)
        
        if proc.returncode == 0 and bin_path.exists() and bin_path.stat().st_size > 0:
            return True, bin_path, None
        else:
            error_msg = proc.stderr if proc.stderr else "joern-parse failed"
            return False, None, error_msg
            
    except subprocess.TimeoutExpired:
        java_file.unlink(missing_ok=True)
        return False, None, "Timeout khi tạo bin"
    except FileNotFoundError:
        java_file.unlink(missing_ok=True)
        return False, None, "Không tìm thấy joern-parse.bat. Vui lòng kiểm tra đường dẫn."
    except Exception as e:
        java_file.unlink(missing_ok=True)
        return False, None, str(e)

def create_json_from_bin(bin_path, script_template, temp_dir):
    """
    Tạo file JSON từ .bin bằng joern script
    Returns: (success, json_content, error_msg)
    """
    script_working = temp_dir / "temp_script.sc"
    
    try:
        # Đọc template
        with open(script_template, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Chuyển đổi path sang forward slashes để tránh lỗi escape
        bin_path_str = str(bin_path).replace('\\', '/')
        
        # Thay thế đường dẫn loadCpg
        updated_content = re.sub(
            r'loadCpg\(".*?"\)',
            f'loadCpg("{bin_path_str}")',
            content
        )
        
        # Ghi script tạm
        with open(script_working, 'w', encoding='utf-8') as f:
            f.write(updated_content)
        
        # Chạy joern
        cmd = f"joern --script {script_working}"
        proc = subprocess.run(
            cmd,
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=300
        )
        
        # Xóa script tạm
        script_working.unlink(missing_ok=True)
        
        if proc.returncode == 0 and proc.stdout:
            return True, proc.stdout, None
        else:
            error_msg = proc.stderr if proc.stderr else "joern script failed"
            return False, None, error_msg
            
    except subprocess.TimeoutExpired:
        script_working.unlink(missing_ok=True)
        return False, None, "Timeout khi tạo json"
    except Exception as e:
        script_working.unlink(missing_ok=True)
        return False, None, str(e)

def process_java_file(input_file, output_file, script_template="graph-for-funcs6.sc", keep_comments=False):
    """
    Xử lý 1 file Java và tạo file JSON output
    """
    print("=" * 70)
    print("JAVA → JSON PIPELINE")
    print("=" * 70)
    
    # Kiểm tra file input
    input_path = Path(input_file)
    if not input_path.exists():
        print(f"❌ Không tìm thấy file: {input_file}")
        return False
    
    # Kiểm tra script template
    if not Path(script_template).exists():
        print(f"❌ Không tìm thấy script: {script_template}")
        return False
    
    # Tạo thư mục tạm
    temp_dir = Path(tempfile.mkdtemp(prefix="java_pipeline_"))
    
    try:
        # Bước 1: Đọc file Java
        print(f"\n📖 Đọc file: {input_file}")
        with open(input_path, 'r', encoding='utf-8') as f:
            java_code = f.read()
        
        original_lines = len(java_code.split('\n'))
        print(f"   Số dòng: {original_lines}")
        
        # Bước 2: Clean code
        if not keep_comments:
            print(f"\n🧹 Loại bỏ comment...")
            cleaned_code = remove_java_comments(java_code)
            
            if not cleaned_code:
                print(f"   ❌ Code rỗng sau khi clean")
                return False
            
            cleaned_lines = len(cleaned_code.split('\n'))
            print(f"   {original_lines} dòng → {cleaned_lines} dòng")
            java_code = cleaned_code
        else:
            print(f"\n⏭️  Bỏ qua bước clean (giữ nguyên comment)")
        
        # Bước 3: Tạo BIN
        print(f"\n🔧 Tạo file .bin tạm...")
        success_bin, bin_path, error_bin = create_bin_from_java(java_code, temp_dir)
        
        if not success_bin:
            print(f"   ❌ Thất bại: {error_bin}")
            return False
        
        print(f"   ✅ Thành công: {bin_path.name}")
        
        # Bước 4: Tạo JSON
        print(f"\n⚙️  Tạo file JSON...")
        success_json, json_content, error_json = create_json_from_bin(
            bin_path, script_template, temp_dir
        )
        
        if not success_json:
            print(f"   ❌ Thất bại: {error_json}")
            return False
        
        print(f"   ✅ Thành công")
        
        # Bước 5: Lưu JSON (loại bỏ dòng đầu tiên)
        print(f"\n💾 Lưu kết quả: {output_file}")
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Loại bỏ dòng đầu tiên của json_content
        lines = json_content.splitlines(keepends=True)
        if lines:
            json_to_write = ''.join(lines[1:])
        else:
            json_to_write = ''
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(json_to_write)
        
        file_size = output_path.stat().st_size
        print(f"   Kích thước: {file_size:,} bytes")
        print(f"   Đã loại bỏ dòng đầu tiên của output")
        
        print("\n" + "=" * 70)
        print("✅ HOÀN THÀNH!")
        print("=" * 70)
        
        return True
        
    except Exception as e:
        print(f"\n❌ Lỗi: {e}")
        import traceback
        traceback.print_exc()
        return False
        
    finally:
        # Dọn dẹp thư mục tạm
        try:
            shutil.rmtree(temp_dir)
        except:
            pass

def main():
    parser = argparse.ArgumentParser(
        description="Chuyển đổi file Java sang JSON graph (AST, CFG, PDG)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ví dụ:
  python3 pipeline.py input.java output.json
  python3 pipeline.py BufferOverflow.java result.json --script graph-for-funcs6.sc
  python3 pipeline.py code.java out.json --keep-comments
        """
    )
    
    parser.add_argument(
        "input",
        help="File Java đầu vào (.java)"
    )
    parser.add_argument(
        "output",
        help="File JSON đầu ra (.json)"
    )
    parser.add_argument(
        "--script", "-s",
        default="graph-for-funcs6.sc",
        help="File Scala script template (mặc định: graph-for-funcs6.sc)"
    )
    parser.add_argument(
        "--keep-comments", "-k",
        action="store_true",
        help="Giữ lại comment trong code (không clean)"
    )
    
    args = parser.parse_args()
    
    # Xử lý file
    success = process_java_file(
        args.input,
        args.output,
        args.script,
        args.keep_comments
    )
    
    return 0 if success else 1

if __name__ == "__main__":
    exit(main())
