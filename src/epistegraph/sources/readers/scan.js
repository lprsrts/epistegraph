// Recognise the text in pictures with macOS, for `with_docling.py`.
//
//     osascript -l JavaScript scan.js
//
// Each line on stdin is the path of a picture. Each line on stdout is a JSON list with
// [text, confidence, [left, bottom, width, height]] for each line of text, with the numbers as
// fractions of the picture from its bottom-left corner. null stands for a picture that failed.
ObjC.import("Foundation");
ObjC.import("Vision");

function recognise(path) {
  const request = $.VNRecognizeTextRequest.alloc.init;
  request.recognitionLevel = 0; // accurate
  request.usesLanguageCorrection = true;
  request.recognitionLanguages = $(["de-DE", "en-US"]);
  const picture = $.NSURL.fileURLWithPath(path);
  const handler = $.VNImageRequestHandler.alloc.initWithURLOptions(picture, $({}));
  if (!handler.performRequestsError($([request]), null)) return null;
  const found = [];
  for (let i = 0; i < request.results.count; i++) {
    const line = request.results.objectAtIndex(i);
    const best = line.topCandidates(1).objectAtIndex(0);
    const box = line.boundingBox;
    found.push([
      best.string.js,
      best.confidence,
      [box.origin.x, box.origin.y, box.size.width, box.size.height],
    ]);
  }
  return found;
}

function run() {
  const input = $.NSFileHandle.fileHandleWithStandardInput;
  const output = $.NSFileHandle.fileHandleWithStandardOutput;
  let waiting = "";
  for (;;) {
    const data = input.availableData;
    if (data.length === 0 || Number(data.length) === 0) return;
    waiting += $.NSString.alloc.initWithDataEncoding(data, $.NSUTF8StringEncoding).js;
    const lines = waiting.split("\n");
    waiting = lines.pop();
    for (const path of lines) {
      let found = null;
      try {
        found = recognise(path);
      } catch (error) {}
      const answer = $(JSON.stringify(found) + "\n");
      output.writeData(answer.dataUsingEncoding($.NSUTF8StringEncoding));
    }
  }
}
