// Optional, offline macOS observations for generated images. No face matching.
import Foundation
import Vision

struct Point: Codable {
    let x: Double
    let y: Double
    let confidence: Double
}

struct Observation: Codable {
    let file: String
    var hands: [[String: Point]]
    var faces: [[String: [[CGFloat]]]]
}

func observe(_ file: String) throws -> Observation {
    let handler = VNImageRequestHandler(url: URL(fileURLWithPath: file), options: [:])
    let hands = VNDetectHumanHandPoseRequest()
    hands.maximumHandCount = 4
    let faces = VNDetectFaceLandmarksRequest()
    try handler.perform([hands, faces])
    var out = Observation(file: URL(fileURLWithPath: file).lastPathComponent, hands: [], faces: [])
    for hand in hands.results ?? [] {
        let points = try hand.recognizedPoints(.all)
        var joints: [String: Point] = [:]
        for (name, point) in points {
            joints[name.rawValue.rawValue] = Point(x: point.location.x, y: 1-point.location.y,
                                                   confidence: Double(point.confidence))
        }
        out.hands.append(joints)
    }
    for face in faces.results ?? [] {
        let rect = face.boundingBox
        var features = ["box":[[rect.minX, 1-rect.maxY, rect.width, rect.height]]]
        if let yaw = face.yaw { features["yaw"] = [[CGFloat(yaw.doubleValue)]] }
        if let roll = face.roll { features["roll"] = [[CGFloat(roll.doubleValue)]] }
        if let l = face.landmarks {
            for (key,region) in [("leftEye",l.leftEye), ("rightEye",l.rightEye),
                                 ("nose",l.nose), ("outerLips",l.outerLips)] {
                if let region = region {
                    features[key] = region.normalizedPoints.map {
                        [rect.minX + $0.x*rect.width, 1-(rect.minY + $0.y*rect.height)]
                    }
                }
            }
        }
        out.faces.append(features)
    }
    return out
}

let encoder = JSONEncoder()
encoder.outputFormatting = [.sortedKeys]
for path in CommandLine.arguments.dropFirst() {
    let record = try observe(path)
    print(String(decoding: try encoder.encode(record), as: UTF8.self))
}
