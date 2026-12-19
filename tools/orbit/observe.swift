// Independent optional offline measurements of generated frames. No fitting inputs.
import Foundation
import Vision

struct Record: Encodable {
    let file: String
    let faces: [[String: [[CGFloat]]]]
}

func measure(_ file: String) throws -> Record {
    let request = VNDetectFaceLandmarksRequest()
    let url = URL(fileURLWithPath: file)
    try VNImageRequestHandler(url: url).perform([request])
    var faces = [[String: [[CGFloat]]]]()
    for obs in request.results ?? [] {
        let rect = obs.boundingBox
        var data = ["box": [[rect.minX, 1 - rect.maxY, rect.width, rect.height]]]
        if let yaw = obs.yaw { data["yaw"] = [[CGFloat(yaw.doubleValue)]] }
        if let roll = obs.roll { data["roll"] = [[CGFloat(roll.doubleValue)]] }
        if let f = obs.landmarks {
            let parts = [("leftEye", f.leftEye), ("rightEye", f.rightEye),
                         ("leftPupil", f.leftPupil), ("rightPupil", f.rightPupil),
                         ("nose", f.nose), ("outerLips", f.outerLips)]
            for (name, segment) in parts {
                data[name] = segment?.normalizedPoints.map {
                    [rect.minX + $0.x * rect.width, 1 - rect.minY - $0.y * rect.height]
                }
            }
        }
        faces.append(data)
    }
    return Record(file: url.lastPathComponent, faces: faces)
}

let encoder = JSONEncoder()
encoder.outputFormatting = [.sortedKeys]
for file in CommandLine.arguments.dropFirst() {
    try autoreleasepool {
        let data = try encoder.encode(measure(file))
        print(String(decoding: data, as: UTF8.self))
    }
}
