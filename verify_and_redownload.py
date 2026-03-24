"""验证图片是否全部下载成功，并重新下载缺失的图片。

用法:
    python verify_and_redownload.py train_dataset.json --image-dir images
    python verify_and_redownload.py train_dataset.json --image-dir images --proxy socks5://127.0.0.1:7897
"""

import argparse
import asyncio
import json
import logging
import random
import sys
from pathlib import Path
from typing import List, Set

import httpx
from coco_lib.objectdetection import ObjectDetectionDataset
from coco_lib.common import Image
from tqdm.asyncio import tqdm

# Configuration
TIMEOUT_SECONDS = 30.0
RETRY_WAIT_MIN = 30
RETRY_WAIT_MAX = 60

# Logger
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
ch = logging.StreamHandler()
ch.setLevel(logging.INFO)
ch.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
logger.addHandler(ch)


def find_missing_images(images: List[Image], image_dir: Path) -> tuple[List[Image], Set[str]]:
    """Check which images from the dataset are missing in the image directory.

    Returns:
        Tuple of (missing_images, present_filenames)
    """
    present: Set[str] = set()
    for f in image_dir.iterdir():
        if f.is_file() and f.suffix.lower() in (".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"):
            present.add(f.name)

    missing: List[Image] = []
    for img in images:
        if img.file_name not in present:
            missing.append(img)

    return missing, present


async def download_single(
    client: httpx.AsyncClient,
    image: Image,
    output_dir: Path,
    proxy: str | None,
) -> bool:
    """Download a single image with retry."""
    url = image.coco_url
    output_path = output_dir / image.file_name

    if not url or url.strip() == "":
        logger.warning(f"Image {image.id} ({image.file_name}) has no URL - skipping")
        return False

    async def _should_retry(exc: Exception) -> bool:
        if isinstance(exc, httpx.HTTPStatusError):
            return exc.response.status_code in (429, 500, 502, 503, 504)
        return isinstance(exc, (
            httpx.TimeoutException, httpx.ConnectError,
            httpx.RemoteProtocolError, httpx.PoolTimeout,
            httpx.ProtocolError, httpx.NetworkError,
        ))

    attempt = 0
    last_error: Exception = None
    while True:
        try:
            response = await client.get(url, timeout=TIMEOUT_SECONDS, follow_redirects=True)
            response.raise_for_status()
            output_path.write_bytes(response.content)
            return True
        except Exception as e:
            last_error = e
            if not await _should_retry(e):
                break
            attempt += 1
            wait_time = min(2 ** attempt * 2, 30)
            await asyncio.sleep(wait_time)

    logger.warning(f"Failed after retries: {image.file_name} - {last_error}")
    return False


async def download_missing(
    missing: List[Image],
    output_dir: Path,
    proxy: str | None,
) -> tuple[int, int]:
    """Re-download all missing images one by one with long random waits."""
    client_kwargs = {"limits": httpx.Limits(max_connections=2, max_keepalive_connections=1)}
    if proxy:
        client_kwargs["proxy"] = proxy

    success = 0
    failed = 0

    async with httpx.AsyncClient(**client_kwargs) as client:
        with tqdm(total=len(missing), desc="🔧 重新下载缺失图片", unit="img", colour="yellow") as pbar:
            for img in missing:
                wait_time = random.uniform(RETRY_WAIT_MIN, RETRY_WAIT_MAX)
                logger.info(f"等待 {wait_time:.0f}s 后下载 {img.file_name}，剩余 {len(missing) - success - failed} 张")
                await asyncio.sleep(wait_time)

                ok = await download_single(client, img, output_dir, proxy)
                if ok:
                    success += 1
                else:
                    failed += 1
                pbar.update(1)
                pbar.set_postfix(success=success, failed=failed)

    return success, failed


def load_json_images(json_path: str) -> List[Image]:
    """Load images from a COCO-format JSON dataset."""
    dataset = ObjectDetectionDataset.load(json_path)
    return dataset.images


async def main_async(args: argparse.Namespace) -> int:
    json_path = Path(args.dataset_path)
    image_dir = Path(args.image_dir)
    proxy = args.proxy

    if not json_path.exists():
        print(f"Dataset file not found: {json_path}")
        return 1

    if not image_dir.exists():
        print(f"Image directory not found: {image_dir}")
        return 1

    print(f"加载数据集: {json_path}")
    images = load_json_images(str(json_path))
    print(f"数据集共 {len(images)} 张图片")

    print(f"\n检查图片目录: {image_dir}")
    missing, present = find_missing_images(images, image_dir)
    print(f"已存在: {len(present)} 张")
    print(f"缺失: {len(missing)} 张")

    if not missing:
        print("\n所有图片均已下载完成！")
        return 0

    print(f"\n开始重新下载 {len(missing)} 张缺失图片...")
    print("提示: 按 Ctrl+C 可随时中断，已下载成功的会保留\n")

    success, failed = await download_missing(missing, image_dir, proxy)

    print("\n" + "=" * 60)
    print(f"重新下载完成!")
    print(f"  成功: {success}")
    print(f"  失败: {failed}")
    print(f"  输出目录: {image_dir.absolute()}")
    print("=" * 60)

    return 0 if failed == 0 else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_path", type=str, help="Path to COCO-format dataset JSON file")
    parser.add_argument("--image-dir", "-o", type=str, default="./images",
                        help="Image directory to verify and download into")
    parser.add_argument("-x", "--proxy", type=str, default=None,
                        help="Proxy URL (e.g., socks5://127.0.0.1:7897)")

    return asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
