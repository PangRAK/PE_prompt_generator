import argparse
import ast
import csv
from pathlib import Path


ALLOWED_COLUMNS = ["frame", "normal", "falldown", "fire", "smoke", "smoking"]


def parse_columns(raw_columns: list[str]) -> list[str]:
    columns: list[str] = []
    for item in raw_columns:
        item = item.strip()
        if not item:
            continue

        if item.startswith("[") and item.endswith("]"):
            try:
                parsed = ast.literal_eval(item)
            except (SyntaxError, ValueError) as exc:
                raise ValueError(f"컬럼 리스트 형식이 올바르지 않습니다: {item}") from exc

            if not isinstance(parsed, list):
                raise ValueError(f"컬럼 리스트 형식이 올바르지 않습니다: {item}")

            for column in parsed:
                if not isinstance(column, str):
                    raise ValueError(f"컬럼명은 문자열이어야 합니다: {parsed}")
                column = column.strip()
                if column:
                    columns.append(column)
            continue

        for column in item.split(","):
            column = column.strip()
            if column:
                columns.append(column)

    if not columns:
        raise ValueError("최소 1개 이상의 컬럼을 지정해야 합니다.")

    invalid_columns = [column for column in columns if column not in ALLOWED_COLUMNS]
    if invalid_columns:
        raise ValueError(
            f"지원하지 않는 컬럼입니다: {invalid_columns}. "
            f"사용 가능 컬럼: {ALLOWED_COLUMNS}"
        )

    deduplicated_columns: list[str] = []
    for column in columns:
        if column not in deduplicated_columns:
            deduplicated_columns.append(column)

    return deduplicated_columns


def filter_csv_file(input_csv: Path, output_csv: Path, selected_columns: list[str]) -> None:
    with input_csv.open("r", newline="", encoding="utf-8-sig") as infile:
        reader = csv.DictReader(infile)

        if reader.fieldnames is None:
            raise ValueError(f"헤더를 읽을 수 없습니다: {input_csv}")

        missing_columns = [column for column in selected_columns if column not in reader.fieldnames]
        if missing_columns:
            raise ValueError(
                f"{input_csv.name} 에 필요한 컬럼이 없습니다: {missing_columns}. "
                f"현재 헤더: {reader.fieldnames}"
            )

        with output_csv.open("w", newline="", encoding="utf-8-sig") as outfile:
            writer = csv.DictWriter(outfile, fieldnames=selected_columns)
            writer.writeheader()

            for row in reader:
                writer.writerow({column: row[column] for column in selected_columns})


def filter_csv_directory(input_dir: Path, output_dir: Path, selected_columns: list[str]) -> int:
    csv_files = sorted(input_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"CSV 파일이 없습니다: {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    for csv_file in csv_files:
        output_csv = output_dir / csv_file.name
        filter_csv_file(csv_file, output_csv, selected_columns)
        print(f"saved: {output_csv}")

    return len(csv_files)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="입력 폴더의 CSV 파일들에서 지정한 컬럼만 남겨 다른 폴더에 저장합니다."
    )
    parser.add_argument(
        "--input-dir",
        required=True,
        help="원본 CSV 파일들이 있는 폴더 경로",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="필터링된 CSV 파일들을 저장할 폴더 경로",
    )
    parser.add_argument(
        "--columns",
        nargs="+",
        required=True,
        help=(
            "남길 컬럼들. 예: --columns frame falldown "
            "또는 --columns frame,falldown "
            "또는 --columns \"['frame', 'falldown']\""
        ),
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    selected_columns = parse_columns(args.columns)

    if not input_dir.exists():
        raise FileNotFoundError(f"입력 폴더가 존재하지 않습니다: {input_dir}")
    if not input_dir.is_dir():
        raise NotADirectoryError(f"입력 경로가 폴더가 아닙니다: {input_dir}")

    processed_count = filter_csv_directory(input_dir, output_dir, selected_columns)
    print(
        f"완료: {processed_count}개 CSV 파일 처리, 남긴 컬럼: {selected_columns}, 출력 폴더: {output_dir}"
    )


if __name__ == "__main__":
    main()
