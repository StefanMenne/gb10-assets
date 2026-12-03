# Prompts for texture-refine

All prompts were tested with edit_image (Qwen-Image-Edit-2511, Lightning 4 steps), image 1 = the render of the
view, image 2 = the reference on grey. Replace the character description (in brackets) with the colors and
materials of your character; keep the parts that hold the geometry and the light.

`{view}` is a short phrase for the camera: "" (3/4 front), " seen from the front at an angle", " seen from the
side", " seen from behind", " seen from behind at an angle", " seen from above", " seen from the side and behind".

## Body view (denoise 0.8)

> Image 1 is a flat, unlit color render of a 3D model of a man standing{view}, on a grey background; image 2
> shows the same man. Repaint image 1 as a detailed, realistic painting of the man from image 2: [olive wool
> overcoat, grey-blue shirt, brown leather belt, blue jeans, brown leather shoes]. Keep exactly the same pose,
> size, position, viewing angle, outline and colors as image 1. Even flat lighting without shadows or
> highlights, plain grey background.

## Head view (denoise 1.0)

> Image 1 is a flat, unlit color render of a 3D model of a man's head{view}, on a grey background; image 2 shows
> the same man. Repaint image 1 as a detailed, realistic painting of the man from image 2: same face, natural
> ears, [dense, short, tousled jet-black hair with fine matte strands that fully covers the scalp, dark stubble
> beard and moustache, fair warm skin, blue-grey eyes], calm expression. Keep the head exactly the same size,
> position, pose, viewing angle and outline as in image 1. Even flat lighting, matte, no shine, no green tint,
> plain grey background.

"matte, no shine" against glossy hair highlights; "fully covers the scalp" against a bald crown in back views;
"no green tint" when the texture or the reference had a green screen.

## Back of the head (az 150-280; denoise 1.0, second pass 0.7)

> Image 1 is a flat, unlit color render of a 3D model of a man's head{view}, on a grey background; image 2 shows
> the same man. Repaint image 1 as a detailed, realistic painting of the back of the head of the man from image
> 2: [dense, short, tousled jet-black hair with fine matte strands] that fully covers the scalp, down to the
> neck, [fair warm skin] on the neck. Keep everything exactly where it is in image 1: the same size, position,
> pose, viewing angle and outline. Even flat lighting, matte, no shine, no green tint, plain grey background.

No "face", "ears" or "eyes" here: with them the model paints an ear and a jaw onto the hair.

## Face close-up (denoise 0.7, after uv_rescale)

`render K 40 -20 --size 1024x1024 --frame head --zoom 1.8 --center X,Y --part head --force`

> Image 1 is a flat, unlit color render of a 3D model of a man's face seen from the front, close up, on a grey
> background; image 2 shows the same man. Repaint image 1 as a detailed, realistic close-up painting of the face
> of the man from image 2: same face, fine skin texture and pores, detailed [blue-grey] eyes with eyelashes,
> [dark stubble beard and moustache with fine hairs, jet-black hair with fine matte strands]. Keep the face
> exactly the same size, position, pose, viewing angle, outline and colors as in image 1. Even flat lighting,
> matte, no shine, plain grey background.

## Fix: hair spots seen from above (small color mask, denoise 1.0)

`mask K --color 00A000 --tol 40 --grow 14` (or a box) over the spots.

> Image 1 is a flat, unlit color render of the top of a man's head seen from above, on a grey background; image
> 2 shows the same man. Repaint the hair in image 1 as [dense, short, tousled jet-black hair with fine matte
> strands], like in image 2. Keep the face, outline and position exactly as in image 1. Even flat lighting,
> matte, no shine, no green tint.

Not with the whole head masked: from above the model paints a face onto the crown.

## Fix: skin patch, e.g. neck below the chin (box, denoise 0.75)

View from below (el -35), `mask K --box ... --grow 4`.

> Image 1 is a flat, unlit color render of a 3D model of a man's head and neck seen from below, on a grey
> background; image 2 shows the same man. Repaint the neck below the beard as smooth fair warm skin with light
> stubble that blends into the beard and the open grey-blue shirt collar. Keep everything else exactly as in
> image 1. Even flat lighting, matte.

At denoise 1.0 the box is filled with one flat color and its edges stay visible; at 0.6 the patch stays.
