from __future__ import annotations

from io import BytesIO
from pathlib import PurePosixPath
from zipfile import BadZipFile, ZipFile

from flask import Flask, jsonify, render_template, request

from processing import (
    INDEX_ORDER,
    clean_zip_member_name,
    is_supported_image,
    process_image_bytes,
)


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 250 * 1024 * 1024


@app.get("/")
def index():
    return render_template("index.html", index_order=INDEX_ORDER)


@app.post("/api/analyze")
def analyze():
    uploaded_files = request.files.getlist("images")
    if not uploaded_files:
        return jsonify({"images": [], "errors": ["Файлы не выбраны"]}), 400

    images = []
    errors = []

    for uploaded_file in uploaded_files:
        filename = display_filename(uploaded_file.filename)
        data = uploaded_file.read()
        if not data:
            errors.append(f"{filename}: пустой файл")
            continue

        if filename.lower().endswith(".zip"):
            zip_images, zip_errors = process_zip(data, filename)
            images.extend(zip_images)
            errors.extend(zip_errors)
            continue

        if not is_supported_image(filename):
            errors.append(f"{filename}: поддерживаются только PNG, JPG, JPEG или ZIP")
            continue

        process_single_image(data, filename, images, errors)

    status_code = 200 if images else 400
    return jsonify({"images": images, "errors": errors}), status_code


def process_zip(data: bytes, zip_name: str) -> tuple[list[dict], list[str]]:
    images: list[dict] = []
    errors: list[str] = []

    try:
        with ZipFile(BytesIO(data)) as zip_file:
            members = sorted(
                (info for info in zip_file.infolist() if not info.is_dir()),
                key=lambda info: info.filename.lower(),
            )
            image_members = [
                info
                for info in members
                if is_supported_image(clean_zip_member_name(info.filename))
            ]

            if not image_members:
                errors.append(f"{zip_name}: в архиве не найдено PNG/JPG/JPEG")

            for member in image_members:
                inner_name = clean_zip_member_name(member.filename)
                display_name = f"{zip_name}/{inner_name}"
                try:
                    process_single_image(
                        zip_file.read(member), display_name, images, errors
                    )
                except RuntimeError as exc:
                    errors.append(f"{display_name}: {exc}")
    except BadZipFile:
        errors.append(f"{zip_name}: не удалось прочитать ZIP-архив")

    return images, errors


def process_single_image(
    data: bytes, display_name: str, images: list[dict], errors: list[str]
) -> None:
    try:
        images.append(process_image_bytes(data, display_name).to_json())
    except Exception as exc:  # noqa: BLE001 - user files can fail in many ways.
        errors.append(f"{display_name}: {exc}")


def display_filename(filename: str | None) -> str:
    if not filename:
        return "image"
    normalized = filename.replace("\\", "/")
    return PurePosixPath(normalized).name or "image"


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
