package main

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"image/jpeg"
	"image/png"
	"os"
	"path/filepath"
)

// MJPEG/PCM AVI writer. It only encodes previously computed NEX pixels/samples.
func au32(b *bytes.Buffer, n int) { binary.Write(b, binary.LittleEndian, uint32(n)) }
func au16(b *bytes.Buffer, n int) { binary.Write(b, binary.LittleEndian, uint16(n)) }
func achunk(b *bytes.Buffer, id string, p []byte) {
	b.WriteString(id)
	au32(b, len(p))
	b.Write(p)
	if len(p)%2 != 0 {
		b.WriteByte(0)
	}
}
func alist(b *bytes.Buffer, id string, p []byte) {
	var q bytes.Buffer
	q.WriteString(id)
	q.Write(p)
	achunk(b, "LIST", q.Bytes())
}
func ash(typ, codec string, scale, rate, len_, buf, sample, w, h int) []byte {
	var b bytes.Buffer
	b.WriteString(typ)
	b.WriteString(codec)
	au32(&b, 0)
	au16(&b, 0)
	au16(&b, 0)
	for _, x := range []int{0, scale, rate, 0, len_, buf, -1, sample} {
		au32(&b, x)
	}
	for _, x := range []int{0, 0, w, h} {
		au16(&b, x)
	}
	return b.Bytes()
}
func makeMovie(dir, out string, fps, count int) {
	if fps < 1 || fps > 60 || count < 1 || count > 3600 {
		fail("invalid frame count or fps")
	}
	wav, e := os.ReadFile(filepath.Join(dir, "resonance.wav"))
	if e != nil {
		fail("%v", e)
	}
	if len(wav) < 44 || string(wav[:4]) != "RIFF" || string(wav[8:16]) != "WAVEfmt " || string(wav[36:40]) != "data" || binary.LittleEndian.Uint16(wav[20:22]) != 1 || binary.LittleEndian.Uint16(wav[22:24]) != 2 || binary.LittleEndian.Uint16(wav[34:36]) != 16 {
		fail("expected NEX stereo PCM WAV")
	}
	rate := int(binary.LittleEndian.Uint32(wav[24:28]))
	if rate < 8000 || rate > 48000 || rate%fps != 0 || len(wav) != 44+count*rate/fps*4 {
		fail("audio/video duration mismatch")
	}
	block := rate / fps * 4
	var media, index bytes.Buffer
	w, h := 0, 0
	add := func(tag string, p []byte, flags int) {
		if media.Len()+len(p) > 128*1024*1024 {
			fail("AVI limit 128 MiB")
		}
		index.WriteString(tag)
		au32(&index, flags)
		au32(&index, media.Len()+4)
		au32(&index, len(p))
		achunk(&media, tag, p)
	}
	for i := 0; i < count; i++ {
		f, e := os.Open(filepath.Join(dir, fmt.Sprintf("frame_%03d.png", i)))
		if e != nil {
			fail("%v", e)
		}
		im, e := png.Decode(f)
		f.Close()
		if e != nil {
			fail("%v", e)
		}
		if i == 0 {
			w = im.Bounds().Dx()
			h = im.Bounds().Dy()
		}
		if w != im.Bounds().Dx() || h != im.Bounds().Dy() || w > 1920 || h > 1920 {
			fail("inconsistent dimensions")
		}
		var j bytes.Buffer
		if e = jpeg.Encode(&j, im, &jpeg.Options{Quality: 92}); e != nil {
			fail("%v", e)
		}
		add("00dc", j.Bytes(), 16)
		add("01wb", wav[44+i*block:44+(i+1)*block], 0)
	}
	var av, hd, vs, as, vf, af, body, final bytes.Buffer
	for _, x := range []int{1000000 / fps, 0, 0, 16, count, 0, 2, w * h * 3, w, h, 0, 0, 0, 0} {
		au32(&av, x)
	}
	achunk(&hd, "avih", av.Bytes())
	achunk(&vs, "strh", ash("vids", "MJPG", 1, fps, count, w*h*3, 0, w, h))
	for _, x := range []int{40, w, h} {
		au32(&vf, x)
	}
	au16(&vf, 1)
	au16(&vf, 24)
	vf.WriteString("MJPG")
	for _, x := range []int{w * h * 3, 0, 0, 0, 0} {
		au32(&vf, x)
	}
	achunk(&vs, "strf", vf.Bytes())
	alist(&hd, "strl", vs.Bytes())
	achunk(&as, "strh", ash("auds", "\x00\x00\x00\x00", 4, rate*4, count*rate/fps, block, 4, 0, 0))
	au16(&af, 1)
	au16(&af, 2)
	au32(&af, rate)
	au32(&af, rate*4)
	au16(&af, 4)
	au16(&af, 16)
	achunk(&as, "strf", af.Bytes())
	alist(&hd, "strl", as.Bytes())
	body.WriteString("AVI ")
	alist(&body, "hdrl", hd.Bytes())
	alist(&body, "movi", media.Bytes())
	achunk(&body, "idx1", index.Bytes())
	achunk(&final, "RIFF", body.Bytes())
	if e = os.WriteFile(out, final.Bytes(), 0644); e != nil {
		fail("%v", e)
	}
	fmt.Println(out)
}
