def build_tools(engine):
    from . import admissions, colleges, compare, costs, majors
    from .queries import Reader

    reader = Reader(engine)
    details = colleges.build(reader)
    stats = admissions.build(reader)
    return [details, stats, costs.build(reader), majors.build(reader),
            compare.build(reader, details, stats)]
