"""gb10-assets command line.

    gb10-assets mcp                                   MCP server over stdio (for Claude Code)
    gb10-assets server [--host 0.0.0.0] [--port 8750] HTTP server on the GB10 system
    gb10-assets health                                server version and queue
    gb10-assets image "prompt" -o DIR [-n 3] [--seed 1] [-W 1328 -H 1328]
    gb10-assets edit "instruction" -i in.png [-i in2.png] -o DIR [-n 2] [--seed 1] [-W 1024 -H 768]
                     [--denoise 0.5] [--mask m.png] [--no-lightning] [--steps N] [--cfg 4]
    gb10-assets voice "description" "text" -o DIR [-l de] [-n 4] [--seed 1]
    gb10-assets speak "text" ["text" ...] -r ref.wav [-t "transcript" | -T ref.txt] -o DIR [-l de]
    gb10-assets speak -f chapter1.txt [-f chapter2.txt] -r ref.wav -T ref.txt -o DIR    # long texts: one wav per file
    gb10-assets speak -f chapter1.txt --voice Narrator -o DIR                         # a saved voice
    gb10-assets voices [save NAME ref.wav -T ref.txt [-l de] [-d "description"] [--replace] | delete NAME]
    gb10-assets speak-multilingual "text" ["text" ...] -r ref.wav -l th -o DIR
    gb10-assets sfx "prompt" ["prompt" ...] -o DIR [-d 10] [-n 2] [--seed 1] [--no-normalize]
    gb10-assets video "prompt" -o DIR [-i first.png [-i last.png]] [-d 5] [-W 1536 -H 1024] [--fps 24] [-n 2] [--frames]
    gb10-assets audio-to-video "prompt" -a song.wav -o DIR [-i first.png] [-d 10]
    gb10-assets control-video "prompt" -c depth.mp4 -o DIR [-i first.png] [-s 0.8] [-n 2] [--frames]
    gb10-assets retake in.mp4 "prompt" --start 2 --end 4 -o DIR [--regenerate video|audio]
    gb10-assets 3d object.png -o DIR [--model trellis2] [--faces 50000] [--texture 2048] [--keep-background]
    gb10-assets cutout image.png [image2.png ...] -o DIR [--mask]
    gb10-assets track FRAMES_DIR -q queries.json -o DIR [--resolution 256]   (or several PNG files)
    gb10-assets blender [FILE ...] (--script NAME | --code FILE.py) -o DIR [-- ARGS ...]   (--list: the scripts)
    gb10-assets status JOB | fetch JOB DIR [--wait 600] | log JOB | cancel JOB
    gb10-assets power-on [--wait 300] [--show]      switch the server's host on (command kept from the server)

Generating commands wait for the result by default (--no-wait: print the job id and return).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _client():
    from .client.http_client import Client

    from .client.power import remember

    c = Client()
    c.check_version()
    remember(c)
    return c


def _submit_and_fetch(args, tool: str, params: dict) -> None:
    c = _client()
    info = c.submit(tool, params)
    print(f"job {info.id} {info.state.value}" + (f" (position {info.queue_position})" if info.queue_position else ""),
          file=sys.stderr)
    if args.no_wait:
        print(info.id)
        return
    info, paths = c.fetch(info.id, args.out, wait=args.timeout, delete=False)
    if info.state.value != "done":
        sys.exit(f"job {info.id} not finished after {args.timeout}s; later: gb10-assets fetch {info.id} {args.out}")
    if tool == "blender":  # the script's output
        print(c.log(info.id), end="", file=sys.stderr)
    for msg in c.warnings(info.id):
        print(f"warning: {msg}", file=sys.stderr)
    c.delete(info.id)
    for p in paths:
        print(p)


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else list(argv)
    script_args: list[str] = []  # blender: everything after -- goes to the script
    if argv[:1] == ["blender"] and "--" in argv:
        i = argv.index("--")
        argv, script_args = argv[:i], argv[i + 1:]

    p = argparse.ArgumentParser(prog="gb10-assets", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("mcp", help="MCP server over stdio")
    s = sub.add_parser("server", help="HTTP server (GB10 system)")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8750)
    sub.add_parser("health", help="server version and queue state")

    gen = argparse.ArgumentParser(add_help=False)
    gen.add_argument("-o", "--out", default=".", help="target directory")
    gen.add_argument("--no-wait", action="store_true", help="only submit, print the job id")
    gen.add_argument("--timeout", type=float, default=3600, help="seconds to wait for the result")

    iq = sub.add_parser("image", parents=[gen], help="text to image (Qwen-Image-2512)")
    iq.add_argument("prompt")
    iq.add_argument("-n", "--count", type=int, default=1)
    iq.add_argument("--seed", type=int)
    iq.add_argument("-W", "--width", type=int, default=1328)
    iq.add_argument("-H", "--height", type=int, default=1328)

    ed = sub.add_parser("edit", parents=[gen], help="edit images with an instruction (Qwen-Image-Edit-2511)")
    ed.add_argument("prompt")
    ed.add_argument("-i", "--image", action="append", required=True, help="input image (1-3, repeatable)")
    ed.add_argument("-n", "--count", type=int, default=1)
    ed.add_argument("--seed", type=int)
    ed.add_argument("-W", "--width", type=int, help="default: like the first image, about 1 megapixel")
    ed.add_argument("-H", "--height", type=int)
    ed.add_argument("--denoise", type=float, default=1.0,
                    help="below 1: start from image 1, only partly noised (output: image 1's size, multiples of 16)")
    ed.add_argument("--mask", help="white = repaint, black = keep; image 1's size")
    ed.add_argument("--mask-grow", type=int, default=0, help="grow the mask by this many pixels")
    ed.add_argument("--no-mask-composite", action="store_true",
                    help="keep the decoded pixels outside the mask instead of image 1's originals")
    ed.add_argument("--no-lightning", action="store_true",
                    help="base model without the Lightning LoRA (40 steps, CFG 4, ~17x slower; switching reloads ~30 s)")
    ed.add_argument("--steps", type=int, help="steps of the whole plan (default 4, without Lightning 40)")
    ed.add_argument("--cfg", type=float, help="default 1 (required with Lightning), without Lightning 4")
    ed.add_argument("--negative", help="negative prompt, only with cfg > 1")

    vo = sub.add_parser("voice", parents=[gen], help="design a voice from a description (Qwen3-TTS VoiceDesign)")
    vo.add_argument("description")
    vo.add_argument("text", help="what the voice says")
    vo.add_argument("-l", "--language", default="auto")
    vo.add_argument("-n", "--count", type=int, default=4)
    vo.add_argument("--seed", type=int)

    sp = sub.add_parser("speak", parents=[gen], help="speak with a cloned voice (Qwen3-TTS Base)")
    sp.add_argument("texts", nargs="*")
    sp.add_argument("-f", "--file", action="append", default=[],
                    help="text file to speak (repeatable); long texts are split at sentence ends, one wav per file")
    who = sp.add_mutually_exclusive_group(required=True)
    who.add_argument("-r", "--ref", help="reference recording of the voice")
    who.add_argument("-v", "--voice", help="saved voice on the server (gb10-assets voices)")
    ref_text = sp.add_mutually_exclusive_group()
    ref_text.add_argument("-t", "--ref-text", help="transcript of the reference")
    ref_text.add_argument("-T", "--ref-text-file", help="file with the transcript (e.g. the .txt of voice)")
    sp.add_argument("-l", "--language", default="auto")
    sp.add_argument("--seed", type=int)

    vs = sub.add_parser("voices", help="saved voices for speak --voice: list, save or delete")
    vs_sub = vs.add_subparsers(dest="voices_cmd")
    vss = vs_sub.add_parser("save", help="save a recording (3-20 s) and its exact transcript as a voice")
    vss.add_argument("name")
    vss.add_argument("audio")
    vss_text = vss.add_mutually_exclusive_group(required=True)
    vss_text.add_argument("-t", "--text", help="exact transcript of the recording")
    vss_text.add_argument("-T", "--text-file", help="file with the transcript (e.g. the .txt of voice)")
    vss.add_argument("-l", "--language", default="auto")
    vss.add_argument("-d", "--description", default="", help="how the voice was made, e.g. its VoiceDesign text")
    vss.add_argument("--replace", action="store_true", help="overwrite a voice of that name")
    vsd = vs_sub.add_parser("delete", help="delete a saved voice")
    vsd.add_argument("name")

    sm = sub.add_parser("speak-multilingual", parents=[gen],
                        help="speak with a cloned voice in other languages such as Thai (Confucius4-TTS)")
    sm.add_argument("texts", nargs="+")
    sm.add_argument("-r", "--ref", required=True, help="reference recording of the voice, any language")
    sm.add_argument("-l", "--language", required=True)
    sm.add_argument("--seed", type=int)

    sx = sub.add_parser("sfx", parents=[gen], help="sound effects and ambience from text (MOSS-SoundEffect v2.0)")
    sx.add_argument("prompts", nargs="+", help="English or Chinese description, one WAV per prompt")
    sx.add_argument("-d", "--duration", type=float, default=10.0, help="seconds per clip (0.5-30)")
    sx.add_argument("-n", "--count", type=int, default=1, help="variants per prompt")
    sx.add_argument("--seed", type=int)
    sx.add_argument("--no-normalize", action="store_true", help="keep the model's level (default: peak -1 dBFS)")

    vi = sub.add_parser("video", parents=[gen], help="text/images to video with sound (LTX-2.5)")
    vi.add_argument("prompt")
    vi.add_argument("-i", "--image", action="append", default=[],
                    help="keyframe image (repeatable, max 4): first frame, or first and last frame, ...")
    vi.add_argument("-d", "--duration", type=float, help=(
        "seconds (1-20); default predicted from the prompt. Memory limit per size: 1536x1024 6 s, 1280x832 9 s, "
        "1024x704 13 s, 768x512 20 s"))
    vi.add_argument("-W", "--width", type=int, help=(
        "multiple of 64; default 1536x1024 or the image's aspect, smaller for longer clips"))
    vi.add_argument("-H", "--height", type=int)
    vi.add_argument("--fps", type=int, default=24)
    vi.add_argument("--frames", action="store_true", help="also every frame lossless as PNGs (zip)")
    vi.add_argument("-n", "--count", type=int, default=1)
    vi.add_argument("--seed", type=int)

    cv = sub.add_parser("control-video", parents=[gen],
                        help="video whose motion follows a depth, canny or pose video (LTX-2.5)")
    cv.add_argument("prompt")
    cv.add_argument("-c", "--control", required=True, help=(
        "control video: depth (near white), canny edges or pose skeletons; sets size, length and fps"))
    cv.add_argument("-i", "--image", help="first frame (the look of the figure)")
    cv.add_argument("-s", "--strength", type=float, default=1.0, help="0.1-1, lower follows the control looser")
    cv.add_argument("--frames", action="store_true", help="also every frame lossless as PNGs (zip)")
    cv.add_argument("-n", "--count", type=int, default=1)
    cv.add_argument("--seed", type=int)

    av = sub.add_parser("audio-to-video", parents=[gen], help="video for an audio track (LTX-2.5)")
    av.add_argument("prompt")
    av.add_argument("-a", "--audio", required=True, help="audio the video is generated for")
    av.add_argument("-i", "--image", help="first frame")
    av.add_argument("-d", "--duration", type=float, help="seconds; default the audio (max 20)")
    av.add_argument("-W", "--width", type=int)
    av.add_argument("-H", "--height", type=int)
    av.add_argument("-n", "--count", type=int, default=1)
    av.add_argument("--seed", type=int)

    rt = sub.add_parser("retake", parents=[gen], help="regenerate a time range of a video (LTX-2.5)")
    rt.add_argument("video")
    rt.add_argument("prompt")
    rt.add_argument("--start", type=float, required=True, help="seconds")
    rt.add_argument("--end", type=float, required=True, help="seconds")
    rt.add_argument("--regenerate", choices=["both", "video", "audio"], default="both")
    rt.add_argument("-n", "--count", type=int, default=1)
    rt.add_argument("--seed", type=int)

    d3 = sub.add_parser("3d", parents=[gen], help="image to textured 3D model, GLB (Pixal3D or TRELLIS.2)")
    d3.add_argument("image")
    d3.add_argument("--model", choices=["pixal3d", "trellis2"], default="pixal3d",
                    help="pixal3d: pixel-aligned to the image; trellis2: TRELLIS.2")
    d3.add_argument("--resolution", type=int, choices=[1024, 1536, 2048], help="voxels, default 1536")
    d3.add_argument("--faces", type=int, default=700_000, help="faces of the mesh")
    d3.add_argument("--texture", type=int, choices=[1024, 2048, 4096], default=2048, help="texture map size")
    d3.add_argument("--texture-guidance", type=float, default=1.0,
                    help="1-5, how strongly the texture follows the image (2-3: more contrast, oversaturated)")
    d3.add_argument("--keep-background", action="store_true", help="do not cut the object out first")
    for side, where in (("left", "its left side, facing the left edge of the picture"), ("back", "behind"),
                        ("right", "its right side, facing the right edge of the picture")):
        d3.add_argument(f"--{side}", help=f"view of the object from {where} (Pixal3D multi-view; image = front)")
    d3.add_argument("-n", "--count", type=int, default=1)
    d3.add_argument("--seed", type=int)

    co = sub.add_parser("cutout", parents=[gen], help="remove the background of images, PNG with alpha (BiRefNet-matting)")
    co.add_argument("images", nargs="+")
    co.add_argument("--mask", action="store_true", help="also save the mask")

    tr = sub.add_parser("track", parents=[gen], help="track points through video frames (TAPNet BootsTAPIR)")
    tr.add_argument("frames", nargs="+", help="PNG frames in order, or a directory of them")
    tr.add_argument("-q", "--queries", required=True, help="JSON: [[frame, x, y], ...] or sprites.py queries output")
    tr.add_argument("--resolution", type=int, default=512, choices=(256, 512))

    bl = sub.add_parser("blender", parents=[gen], help="run a Blender script on files (bundled script or own code)",
                        usage="gb10-assets blender [FILE ...] (--script NAME | --code FILE.py) [-o DIR] [--no-wait] "
                              "[-- ARGS ...]",
                        description="Arguments after -- go to the script; local paths of FILEs among them are "
                                    "replaced by the file names on the server. The script writes its results "
                                    "into its working directory.")
    bl.add_argument("files", nargs="*", help="input files")
    bl.add_argument("--script", help="bundled script (--list)")
    bl.add_argument("--code", help="local Python file to run instead")
    bl.add_argument("--list", action="store_true", help="list the bundled scripts")

    po = sub.add_parser("power-on", help="switch the server's host on with the command kept from the server")
    po.add_argument("--wait", type=float, default=300, help="seconds to wait for the server (0: do not wait)")
    po.add_argument("--show", action="store_true", help="only show the kept command")

    for name in ("status", "log", "cancel"):
        sub.add_parser(name).add_argument("job")
    f = sub.add_parser("fetch", help="download results")
    f.add_argument("job")
    f.add_argument("out")
    f.add_argument("--wait", type=float, default=0)
    a = p.parse_args(argv)
    if a.cmd == "blender":
        if a.list:
            from .shared.schemas import BLENDER_SCRIPTS
            for name, usage in BLENDER_SCRIPTS.items():
                print(f"{name:14} {usage}")
            return
        if (a.script is None) == (a.code is None):
            p.error("blender: give --script NAME or --code FILE.py")

    try:
        from .client.http_client import ApiError
    except ImportError:  # server-only install without the [client] extra
        class ApiError(Exception):  # type: ignore[no-redef]
            pass

    try:
        if a.cmd == "mcp":
            from .client.mcp_server import run
            run()
        elif a.cmd == "server":
            from .server.app import serve
            serve(a.host, a.port)
        elif a.cmd == "health":
            from .client.http_client import Client
            from .client.power import remember
            c = Client()
            print(c.health().model_dump_json(indent=2))
            remember(c)
        elif a.cmd == "image":
            _submit_and_fetch(a, "qwen-image", {"prompt": a.prompt, "count": a.count, "seed": a.seed,
                                                "width": a.width, "height": a.height})
        elif a.cmd == "edit":
            params = {"prompt": a.prompt, "images": a.image, "count": a.count, "seed": a.seed, "width": a.width,
                      "height": a.height, "denoise": a.denoise, "mask": a.mask, "lightning": not a.no_lightning,
                      "steps": a.steps, "cfg": a.cfg, "negative_prompt": a.negative}
            if a.mask:
                params.update(mask_grow=a.mask_grow, mask_composite=not a.no_mask_composite)
            _submit_and_fetch(a, "qwen-image-edit", params)
        elif a.cmd == "voice":
            _submit_and_fetch(a, "qwen-tts", {"texts": [a.text], "voice_description": a.description,
                                              "language": a.language, "count": a.count, "seed": a.seed})
        elif a.cmd == "speak":
            ref_text = Path(a.ref_text_file).read_text().strip() if a.ref_text_file else a.ref_text
            texts = a.texts + [Path(f).read_text(encoding="utf-8").strip() for f in a.file]
            if not texts:
                raise SystemExit("speak: give texts or text files (-f)")
            if a.voice and ref_text:
                raise SystemExit("speak: a saved voice brings its own transcript, leave out -t/-T")
            _submit_and_fetch(a, "qwen-tts", {"texts": texts, "reference_audio": a.ref, "reference_text": ref_text,
                                              "voice": a.voice, "language": a.language, "seed": a.seed})
        elif a.cmd == "voices":
            c = _client()
            if a.voices_cmd == "save":
                text = Path(a.text_file).read_text(encoding="utf-8").strip() if a.text_file else a.text
                v = c.save_voice(a.name, a.audio, text, a.language, a.description, a.replace)
                print(f"saved voice {v.name!r}")
            elif a.voices_cmd == "delete":
                c.delete_voice(a.name)
            else:
                for v in c.voices():
                    print(f"{v.name}\t{v.language}\t{v.text[:60]}" + (f"\t({v.description[:60]})" if v.description else ""))
        elif a.cmd == "speak-multilingual":
            _submit_and_fetch(a, "confucius-tts", {"texts": a.texts, "reference_audio": a.ref,
                                                   "language": a.language, "seed": a.seed})
        elif a.cmd == "sfx":
            _submit_and_fetch(a, "moss-sfx", {"prompts": a.prompts, "duration_s": a.duration,
                                              "normalize": not a.no_normalize, "count": a.count, "seed": a.seed})
        elif a.cmd == "video":
            _submit_and_fetch(a, "ltx-video", {"prompt": a.prompt, "images": a.image, "duration_s": a.duration,
                                               "width": a.width, "height": a.height, "fps": a.fps,
                                               "frames": a.frames, "count": a.count, "seed": a.seed})
        elif a.cmd == "control-video":
            _submit_and_fetch(a, "ltx-video", {"prompt": a.prompt, "control_video": a.control,
                                               "images": [a.image] if a.image else [],
                                               "control_strength": a.strength, "frames": a.frames,
                                               "count": a.count, "seed": a.seed})
        elif a.cmd == "audio-to-video":
            _submit_and_fetch(a, "ltx-video", {"prompt": a.prompt, "audio": a.audio,
                                               "images": [a.image] if a.image else [], "duration_s": a.duration,
                                               "width": a.width, "height": a.height, "count": a.count,
                                               "seed": a.seed})
        elif a.cmd == "retake":
            _submit_and_fetch(a, "ltx-video", {"video": a.video, "prompt": a.prompt, "start_s": a.start,
                                               "end_s": a.end, "regenerate": a.regenerate, "count": a.count,
                                               "seed": a.seed})
        elif a.cmd == "3d":
            _submit_and_fetch(a, "pixal3d", {"image": a.image, "remove_background": not a.keep_background,
                                             "model": a.model, "resolution": a.resolution, "max_faces": a.faces,
                                             "texture_size": a.texture,
                                             "texture_guidance": a.texture_guidance, "count": a.count, "seed": a.seed,
                                             "left": a.left, "back": a.back, "right": a.right})
        elif a.cmd == "cutout":
            _submit_and_fetch(a, "birefnet", {"images": a.images, "mask": a.mask})
        elif a.cmd == "track":
            from .client.http_client import track_params
            _submit_and_fetch(a, "tapnet", track_params(a.frames, a.queries, a.resolution))
        elif a.cmd == "blender":
            code = Path(a.code).read_text() if a.code else None
            _submit_and_fetch(a, "blender", {"files": a.files, "script": a.script, "code": code,
                                             "args": script_args})
        elif a.cmd == "power-on":
            from .client import power
            from .client.http_client import Client
            c = Client()
            if a.show:
                cmd = power.stored(c.url)
                print(cmd.model_dump_json(indent=2) if cmd else f"no power-on command kept for {c.url} "
                      f"({power.store_path()})")
            else:
                print(power.power_on(c, wait=a.wait, log=lambda m: print(m, file=sys.stderr)))
        elif a.cmd == "status":
            print(_client().status(a.job).model_dump_json(indent=2, exclude_none=True))
        elif a.cmd == "log":
            print(_client().log(a.job), end="")
        elif a.cmd == "cancel":
            _client().delete(a.job)
        elif a.cmd == "fetch":
            info, paths = _client().fetch(a.job, a.out, wait=a.wait)
            if info.state.value != "done":
                sys.exit(f"job {a.job} is {info.state.value}")
            for path in paths:
                print(path)
    except ApiError as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    main()
